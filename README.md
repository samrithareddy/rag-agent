# Real-Time RAG Agent for Enterprise Support

A production-grade **Retrieval-Augmented Generation (RAG)** pipeline that powers intelligent enterprise support systems. Combines dense vector search, GPT-4 generation, and Redis-backed conversation memory to resolve support queries in under 2 minutes on average.

---

## Key Performance Metrics

| Metric | Value |
|---|---|
| Documents Ingested | 50,000+ |
| Vector Retrieval Latency | < 200ms |
| Daily Query Capacity | 10,000+ |
| Answer Accuracy | 90% |
| Ticket Resolution Time Reduction | 83% |
| Avg Resolution Time | 2 min (from 12 min) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| LLM | GPT-4 via OpenAI API |
| Vector Store | Pinecone (serverless) |
| Reranking | Cohere Rerank v3 |
| Conversation Memory | Redis |
| Document Ingestion | LangChain + Python |
| Embedding Model | text-embedding-ada-002 |
| Human Fallback Queue | AWS SQS |
| Embedding Cache | AWS S3 |
| Deployment | Docker + Docker Compose |

---

## Architecture Overview

```
User Query
    │
    ▼
FastAPI Gateway
    │
    ├──▶ Redis Memory Lookup (conversation history)
    │
    ▼
Pinecone ANN Search (top-20 recall)
    │
    ▼
Cohere Reranker (top-5 precision)
    │
    ▼
GPT-4 Prompt Assembly + Generation
    │
    ▼
Confidence Scoring
    │
    ├──▶ Score ≥ 0.80  →  Auto-respond (68% of queries)
    ├──▶ 0.65–0.79     →  Respond + flag for review (22%)
    └──▶ Score < 0.65  →  Human Agent Fallback via SQS (10%)
```

---

## Repository Structure

```
rag-agent/
├── app/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # Pydantic settings
│   ├── dependencies.py          # Dependency injection
│   ├── routers/
│   │   ├── query.py             # POST /query
│   │   ├── ingest.py            # POST /ingest
│   │   └── sessions.py          # GET/DELETE /sessions/{id}
│   ├── services/
│   │   ├── retriever.py         # Pinecone ANN + Cohere reranking
│   │   ├── generator.py         # GPT-4 prompt assembly + generation
│   │   ├── memory.py            # Redis session management
│   │   ├── confidence.py        # Composite confidence scoring
│   │   └── fallback.py          # Human-agent SQS queue
│   └── models/
│       └── schemas.py           # Pydantic request/response models
├── ingestion/
│   ├── pipeline.py              # Main ingestion orchestrator
│   ├── chunkers.py              # Semantic, recursive, markdown chunkers
│   └── loaders.py               # PDF, DOCX, HTML, CSV loaders
├── tests/
│   ├── test_retriever.py
│   ├── test_generator.py
│   └── test_confidence.py
├── notebooks/
│   └── eval_pipeline.ipynb      # Accuracy + latency benchmarking
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/samrithareddy/rag-agent.git
cd rag-agent
cp .env.example .env
# Fill in your API keys in .env
```

### 2. Run with Docker Compose

```bash
docker-compose up --build
```

The API will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### 3. Run Locally

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

---

## API Reference

### `POST /query`
Submit a support query. Returns answer, source citations, confidence score, and latency.

```json
{
  "query": "How do I reset my password?",
  "session_id": "sess-abc123",
  "user_id": "user-001",
  "namespace": "default"
}
```

**Response:**
```json
{
  "answer": "You can reset your password via Settings > Security > Reset Password.",
  "sources": [...],
  "confidence_score": 0.87,
  "confidence_band": "high",
  "session_id": "sess-abc123",
  "fallback_triggered": false,
  "retrieval_latency_ms": 143.2,
  "total_latency_ms": 1050.4
}
```

### `POST /ingest`
Trigger document ingestion from a local or S3 path.

```json
{
  "source_path": "/data/support-docs",
  "namespace": "support-v2",
  "doc_type": "faq",
  "department": "engineering"
}
```

### `GET /sessions/{session_id}?user_id=...`
Retrieve full conversation history for a session.

### `DELETE /sessions/{session_id}?user_id=...`
Clear session memory from Redis.

### `GET /health`
Check connectivity to Pinecone, Redis, and OpenAI.

### `GET /metrics`
Real-time query stats, latency percentiles, and accuracy trends.

---

## Document Ingestion Pipeline

### Chunking Strategies

| Strategy | Chunk Size | Overlap | Use Case |
|---|---|---|---|
| Recursive Text Splitter | 512 tokens | 64 tokens | General documents, FAQs |
| Semantic Chunker | Variable | Sentence boundary | Long-form docs, manuals |
| Markdown Splitter | Header-based | 0 | Knowledge base articles |

### Embedding & Caching

- **Production**: `text-embedding-ada-002` (1536 dimensions)
- **Dev/cost-sensitive**: `all-MiniLM-L6-v2` (384 dimensions)
- Embeddings are cached in S3 using content hash comparison — only new/changed documents are re-embedded, reducing cost from ~$25/run to near zero for incremental updates.

---

## Two-Stage Retrieval

**Stage 1 — Recall:** Pinecone ANN retrieves top-20 candidates via cosine similarity on dense embeddings. Prioritizes recall to avoid dropping relevant documents.

**Stage 2 — Precision:** Cohere Rerank API rescores top-20 against the query and returns top-5. Achieves the latency of fast ANN search with the accuracy of a full cross-encoder.

### Latency Breakdown

| Operation | P50 | P99 |
|---|---|---|
| Query Embedding | 18ms | 35ms |
| Pinecone ANN Search | 55ms | 90ms |
| Cohere Rerank | 70ms | 120ms |
| GPT-4 Generation | 900ms | 2100ms |
| **Total (cached)** | **145ms** | **248ms** |
| **Total (cold)** | **1100ms** | **2400ms** |

> Sub-200ms SLA refers to the vector search + reranking stage (pre-LLM). End-to-end with GPT-4 streaming is typically under 1s to first token.

---

## Confidence Scoring & Human Fallback

A composite confidence score is computed before every response:

```
Final Score = 0.35 × retrieval_score
            + 0.35 × reranker_score
            + 0.30 × llm_self_assessment
```

| Band | Score Range | Action | Frequency |
|---|---|---|---|
| High Confidence | ≥ 0.80 | Auto-respond | 68% |
| Medium Confidence | 0.65 – 0.79 | Respond + flag | 22% |
| Low Confidence | < 0.65 | Human fallback via SQS | 10% |

Low-confidence queries are routed to SQS with the original query, retrieved context, and partial answer surfaced to human agents for efficient review.

---

## Redis Conversation Memory

Each session maintains a sliding window of the last **10 turns** in Redis with a 30-minute TTL.

```
Key:    session:{user_id}:{session_id}
Fields: turns (JSON), created_at, last_active, turn_count
TTL:    1800 seconds
```

If conversation history exceeds the token budget, a summarization LLM call compresses older turns into a running summary capped at 500 tokens — enabling coherent multi-turn support without context overflow.

---

## Evaluation Results

| Metric | Baseline (Keyword Search) | RAG System | Improvement |
|---|---|---|---|
| Answer Accuracy | 51% | 90% | +39pp |
| Avg Resolution Time | 12 minutes | 2 minutes | −83% |
| Escalation Rate | 38% | 10% | −28pp |
| Retrieval Latency (P95) | N/A (manual) | 198ms | Sub-200ms SLA |
| Daily Query Capacity | ~2,000 (manual) | 10,000+ | 5× throughput |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Environment Variables

See `.env.example` for all required variables:

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key |
| `PINECONE_API_KEY` | Pinecone API key |
| `PINECONE_INDEX_NAME` | Pinecone index name |
| `COHERE_API_KEY` | Cohere API key for reranking |
| `REDIS_URL` | Redis connection URL |
| `SQS_QUEUE_URL` | AWS SQS queue for human fallback |
| `S3_BUCKET_NAME` | S3 bucket for embedding cache |
| `CONFIDENCE_THRESHOLD_HIGH` | Score threshold for high confidence (default: 0.80) |
| `CONFIDENCE_THRESHOLD_LOW` | Score threshold for fallback (default: 0.65) |

---

## Future Enhancements

- **Hybrid retrieval**: Combine dense (Pinecone) + sparse (BM25) scores with Reciprocal Rank Fusion for improved recall on rare terms
- **Fine-tuned embeddings**: Domain-specific embedding model trained on support ticket data
- **Agentic RAG**: LangGraph-based multi-step agent for complex multi-hop queries
- **Streaming responses**: SSE-based streaming to reduce perceived latency to <100ms first token
- **Automated evaluation**: RAGAS integration for continuous precision/recall/faithfulness monitoring

---

## Author

**Samritha Reddy Balam** · Seattle, WA · Software Engineer
