from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum


class ConfidenceBand(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Source(BaseModel):
    doc_id: str
    source: str
    doc_type: str
    department: str
    score: float
    chunk_text: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(..., description="Unique session identifier")
    user_id: str = Field(..., description="Unique user identifier")
    namespace: Optional[str] = Field(default="default", description="Pinecone namespace")
    top_k: Optional[int] = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    confidence_score: float
    confidence_band: ConfidenceBand
    session_id: str
    fallback_triggered: bool = False
    retrieval_latency_ms: float
    total_latency_ms: float


class IngestRequest(BaseModel):
    source_path: str = Field(..., description="S3 path or local path to documents")
    namespace: str = Field(default="default")
    doc_type: str = Field(default="general")
    department: str = Field(default="support")
    force_reembed: bool = Field(default=False)


class IngestResponse(BaseModel):
    chunks_ingested: int
    documents_processed: int
    namespace: str
    skipped_cached: int


class SessionTurn(BaseModel):
    role: str
    content: str
    timestamp: str


class SessionResponse(BaseModel):
    session_id: str
    user_id: str
    turns: List[SessionTurn]
    turn_count: int
    created_at: str
    last_active: str


class HealthResponse(BaseModel):
    status: str
    pinecone: str
    redis: str
    openai: str


class MetricsResponse(BaseModel):
    total_queries: int
    avg_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    accuracy_estimate: float
    fallback_rate: float
    high_confidence_rate: float
    medium_confidence_rate: float
    low_confidence_rate: float
