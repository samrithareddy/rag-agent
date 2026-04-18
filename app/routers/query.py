import time

from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import ConfidenceBand, QueryRequest, QueryResponse
from app.services.confidence import compute_confidence, get_confidence_band, should_fallback
from app.services.generator import generate_answer
from app.services.memory import RedisMemoryService
from app.services.retriever import RetrieverService
from app.dependencies import get_retriever, get_memory, get_fallback, get_settings

router = APIRouter(prefix="/query", tags=["Query"])


@router.post("", response_model=QueryResponse)
async def query_endpoint(
    req: QueryRequest,
    retriever: RetrieverService = Depends(get_retriever),
    memory: RedisMemoryService = Depends(get_memory),
    settings=Depends(get_settings),
):
    t_start = time.monotonic()

    # Retrieve conversation history
    history = await memory.format_for_prompt(req.user_id, req.session_id)

    # Two-stage retrieval + reranking
    sources, retrieval_latency, cosine_scores = await retriever.retrieve(
        req.query, namespace=req.namespace
    )

    if not sources:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    # Generate answer with GPT-4
    from app.dependencies import get_openai_client
    openai_client = get_openai_client()
    answer, llm_self_score = await generate_answer(
        openai_client, req.query, sources, history, model=settings.LLM_MODEL
    )

    # Confidence scoring
    top_reranker_score = sources[0].score if sources else 0.0
    confidence = compute_confidence(cosine_scores, top_reranker_score, llm_self_score)
    band = get_confidence_band(confidence)
    fallback_triggered = should_fallback(confidence)

    # Route low-confidence to human queue
    if fallback_triggered:
        fallback = get_fallback()
        if fallback:
            await fallback.route_to_human(
                req.session_id, req.user_id, req.query, answer, sources, confidence
            )

    # Persist turn to Redis memory
    await memory.add_turn(req.user_id, req.session_id, "user", req.query)
    await memory.add_turn(req.user_id, req.session_id, "assistant", answer)

    total_latency = (time.monotonic() - t_start) * 1000

    return QueryResponse(
        answer=answer,
        sources=sources,
        confidence_score=confidence,
        confidence_band=band,
        session_id=req.session_id,
        fallback_triggered=fallback_triggered,
        retrieval_latency_ms=round(retrieval_latency, 2),
        total_latency_ms=round(total_latency, 2),
    )
