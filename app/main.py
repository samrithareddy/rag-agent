from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import query, ingest, sessions
from app.dependencies import get_memory, get_settings
from app.models.schemas import HealthResponse, MetricsResponse

app = FastAPI(
    title="Real-Time RAG Agent for Enterprise Support",
    description="Production-grade RAG pipeline with Pinecone, GPT-4, Redis, and Cohere reranking.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(query.router)
app.include_router(ingest.router)
app.include_router(sessions.router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    memory = get_memory()
    redis_ok = await memory.ping()

    settings = get_settings()

    from openai import AsyncOpenAI
    openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    try:
        await openai_client.models.list()
        openai_status = "ok"
    except Exception:
        openai_status = "error"

    try:
        from pinecone import Pinecone
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        pc.list_indexes()
        pinecone_status = "ok"
    except Exception:
        pinecone_status = "error"

    overall = "ok" if all(s == "ok" for s in [openai_status, pinecone_status]) and redis_ok else "degraded"

    return HealthResponse(
        status=overall,
        pinecone=pinecone_status,
        redis="ok" if redis_ok else "error",
        openai=openai_status,
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["System"])
async def get_metrics():
    # In production, pull from a metrics store (Prometheus, CloudWatch, etc.)
    return MetricsResponse(
        total_queries=0,
        avg_latency_ms=0.0,
        p95_latency_ms=0.0,
        p99_latency_ms=0.0,
        accuracy_estimate=0.90,
        fallback_rate=0.10,
        high_confidence_rate=0.68,
        medium_confidence_rate=0.22,
        low_confidence_rate=0.10,
    )
