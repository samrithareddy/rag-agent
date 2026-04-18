import hashlib
import json
import os
import time
from typing import List

import boto3
from langchain_core.documents import Document
from openai import OpenAI
from pinecone import Pinecone

from ingestion.chunkers import chunk_documents
from ingestion.loaders import load_documents


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _gen_id(chunk: Document) -> str:
    source = chunk.metadata.get("source", "unknown")
    return f"{_content_hash(source)}-{_content_hash(chunk.page_content)}"


def _load_embedding_cache(s3_client, bucket: str, namespace: str) -> dict:
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=f"embedding_cache/{namespace}.json")
        return json.loads(obj["Body"].read())
    except Exception:
        return {}


def _save_embedding_cache(s3_client, bucket: str, namespace: str, cache: dict):
    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=f"embedding_cache/{namespace}.json",
            Body=json.dumps(cache),
        )
    except Exception as e:
        print(f"Warning: Could not save embedding cache: {e}")


async def run_ingestion_pipeline(
    source_path: str,
    namespace: str = "default",
    doc_type: str = "general",
    department: str = "support",
    force_reembed: bool = False,
) -> dict:
    settings_openai_key = os.getenv("OPENAI_API_KEY", "")
    pinecone_key = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "rag-enterprise-support")
    s3_bucket = os.getenv("S3_BUCKET_NAME", "")
    aws_region = os.getenv("AWS_REGION", "us-east-1")

    # Load documents
    docs = load_documents(source_path, doc_type=doc_type, department=department)

    # Chunk documents
    chunks = chunk_documents(docs, doc_type=doc_type, openai_api_key=settings_openai_key)

    # Load embedding cache from S3
    s3_client = boto3.client("s3", region_name=aws_region) if s3_bucket else None
    cache = _load_embedding_cache(s3_client, s3_bucket, namespace) if s3_client else {}

    openai_client = OpenAI(api_key=settings_openai_key)
    pc = Pinecone(api_key=pinecone_key)
    index = pc.Index(pinecone_index_name)

    vectors_to_upsert = []
    skipped = 0

    for chunk in chunks:
        chunk_id = _gen_id(chunk)
        content_hash = _content_hash(chunk.page_content)

        if not force_reembed and cache.get(chunk_id) == content_hash:
            skipped += 1
            continue

        response = openai_client.embeddings.create(
            input=chunk.page_content,
            model="text-embedding-ada-002",
        )
        embedding = response.data[0].embedding

        metadata = {**chunk.metadata, "text": chunk.page_content[:1000]}
        vectors_to_upsert.append((chunk_id, embedding, metadata))
        cache[chunk_id] = content_hash

        # Upsert in batches of 100
        if len(vectors_to_upsert) >= 100:
            index.upsert(vectors=vectors_to_upsert, namespace=namespace)
            vectors_to_upsert = []

    if vectors_to_upsert:
        index.upsert(vectors=vectors_to_upsert, namespace=namespace)

    if s3_client:
        _save_embedding_cache(s3_client, s3_bucket, namespace, cache)

    return {
        "chunks_ingested": len(chunks) - skipped,
        "documents_processed": len(docs),
        "namespace": namespace,
        "skipped_cached": skipped,
    }
