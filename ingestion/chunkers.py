from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings


def get_recursive_splitter(chunk_size: int = 512, chunk_overlap: int = 64) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def get_semantic_chunker(openai_api_key: str) -> SemanticChunker:
    embeddings = OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=openai_api_key,
    )
    return SemanticChunker(embeddings, breakpoint_threshold_type="percentile")


def get_markdown_splitter() -> MarkdownHeaderTextSplitter:
    headers = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    return MarkdownHeaderTextSplitter(headers_to_split_on=headers)


def chunk_documents(
    docs: List[Document],
    doc_type: str = "general",
    openai_api_key: str = "",
) -> List[Document]:
    if doc_type in ("kb_article", "markdown"):
        splitter = get_markdown_splitter()
        chunks = []
        for doc in docs:
            chunks.extend(splitter.split_text(doc.page_content))
        return chunks

    if doc_type in ("manual", "long_form") and openai_api_key:
        splitter = get_semantic_chunker(openai_api_key)
        return splitter.create_documents([d.page_content for d in docs], metadatas=[d.metadata for d in docs])

    # Default: recursive splitter for general docs and FAQs
    splitter = get_recursive_splitter()
    return splitter.split_documents(docs)
