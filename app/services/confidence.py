from typing import List

from app.models.schemas import ConfidenceBand, Source


WEIGHT_RETRIEVAL = 0.35
WEIGHT_RERANKER = 0.35
WEIGHT_LLM_SELF = 0.30


def compute_confidence(
    cosine_scores: List[float],
    top_reranker_score: float,
    llm_self_score: float,
) -> float:
    retrieval_score = sum(cosine_scores[:3]) / max(len(cosine_scores[:3]), 1)
    score = (
        WEIGHT_RETRIEVAL * retrieval_score
        + WEIGHT_RERANKER * top_reranker_score
        + WEIGHT_LLM_SELF * llm_self_score
    )
    return round(min(max(score, 0.0), 1.0), 4)


def get_confidence_band(score: float) -> ConfidenceBand:
    if score >= 0.80:
        return ConfidenceBand.HIGH
    elif score >= 0.65:
        return ConfidenceBand.MEDIUM
    return ConfidenceBand.LOW


def should_fallback(score: float) -> bool:
    return score < 0.65
