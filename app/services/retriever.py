import time
from typing import List, Tuple

import cohere
from openai import AsyncOpenAI
from pinecone import Pinecone

from app.models.schemas import Source


class RetrieverService:
    def __init__(
        self,
        openai_client: AsyncOpenAI,
        pinecone_index,
        cohere_client: cohere.AsyncClient,
        embedding_model: str = "text-embedding-ada-002",
        top_k_recall: int = 20,
        top_k_precision: int = 5,
    ):
        self.openai = openai_client
        self.index = pinecone_index
        self.cohere = cohere_client
        self.embedding_model = embedding_model
        self.top_k_recall = top_k_recall
        self.top_k_precision = top_k_precision

    async def embed_query(self, query: str) -> List[float]:
        response = await self.openai.embeddings.create(
            input=query,
            model=self.embedding_model,
        )
        return response.data[0].embedding

    async def retrieve(
        self, query: str, namespace: str = "default"
    ) -> Tuple[List[Source], float, List[float]]:
        t0 = time.monotonic()

        # Stage 1: ANN recall from Pinecone
        query_embedding = await self.embed_query(query)
        results = self.index.query(
            vector=query_embedding,
            top_k=self.top_k_recall,
            namespace=namespace,
            include_metadata=True,
        )
        candidates = results.matches

        if not candidates:
            return [], (time.monotonic() - t0) * 1000, []

        # Stage 2: Rerank with Cohere
        docs = [m.metadata.get("text", "") for m in candidates]
        rerank_response = await self.cohere.rerank(
            query=query,
            documents=docs,
            top_n=self.top_k_precision,
            model="rerank-english-v3.0",
        )

        retrieval_latency = (time.monotonic() - t0) * 1000

        reranked_sources = []
        cosine_scores = []
        for result in rerank_response.results:
            match = candidates[result.index]
            meta = match.metadata or {}
            reranked_sources.append(Source(
                doc_id=match.id,
                source=meta.get("source", ""),
                doc_type=meta.get("doc_type", ""),
                department=meta.get("department", ""),
                score=result.relevance_score,
                chunk_text=docs[result.index],
            ))
            cosine_scores.append(match.score)

        return reranked_sources, retrieval_latency, cosine_scores[:3]
