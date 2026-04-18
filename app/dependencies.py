from functools import lru_cache
from typing import Optional

import cohere
from openai import AsyncOpenAI
from pinecone import Pinecone

from app.config import Settings
from app.services.memory import RedisMemoryService
from app.services.retriever import RetrieverService
from app.services.fallback import FallbackService


@lru_cache()
def get_settings() -> Settings:
    return Settings()


def get_openai_client() -> AsyncOpenAI:
    settings = get_settings()
    return AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


def get_pinecone_index():
    settings = get_settings()
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return pc.Index(settings.PINECONE_INDEX_NAME)


def get_retriever() -> RetrieverService:
    settings = get_settings()
    return RetrieverService(
        openai_client=get_openai_client(),
        pinecone_index=get_pinecone_index(),
        cohere_client=cohere.AsyncClient(api_key=settings.COHERE_API_KEY),
        embedding_model=settings.EMBEDDING_MODEL,
        top_k_recall=settings.TOP_K_RECALL,
        top_k_precision=settings.TOP_K_PRECISION,
    )


def get_memory() -> RedisMemoryService:
    settings = get_settings()
    return RedisMemoryService(
        redis_url=settings.REDIS_URL,
        ttl=settings.REDIS_TTL,
        window_size=settings.SESSION_WINDOW_SIZE,
    )


def get_fallback() -> Optional[FallbackService]:
    settings = get_settings()
    if not settings.SQS_QUEUE_URL:
        return None
    return FallbackService(
        sqs_queue_url=settings.SQS_QUEUE_URL,
        aws_region=settings.AWS_REGION,
    )
