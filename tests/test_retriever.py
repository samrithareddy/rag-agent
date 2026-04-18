import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.services.retriever import RetrieverService
from app.models.schemas import Source


@pytest.fixture
def mock_retriever():
    openai_client = AsyncMock()
    openai_client.embeddings.create = AsyncMock(
        return_value=MagicMock(data=[MagicMock(embedding=[0.1] * 1536)])
    )

    pinecone_index = MagicMock()
    pinecone_index.query.return_value = MagicMock(
        matches=[
            MagicMock(
                id="chunk-001",
                score=0.92,
                metadata={
                    "text": "Reset your password via the account settings page.",
                    "source": "docs/faq.pdf",
                    "doc_type": "faq",
                    "department": "support",
                },
            )
        ]
    )

    cohere_client = AsyncMock()
    cohere_client.rerank = AsyncMock(
        return_value=MagicMock(
            results=[MagicMock(index=0, relevance_score=0.88)]
        )
    )

    return RetrieverService(
        openai_client=openai_client,
        pinecone_index=pinecone_index,
        cohere_client=cohere_client,
    )


@pytest.mark.asyncio
async def test_retrieve_returns_sources(mock_retriever):
    sources, latency, cosine_scores = await mock_retriever.retrieve("How do I reset my password?")
    assert len(sources) == 1
    assert isinstance(sources[0], Source)
    assert sources[0].score == 0.88
    assert latency > 0


@pytest.mark.asyncio
async def test_retrieve_empty_results():
    openai_client = AsyncMock()
    openai_client.embeddings.create = AsyncMock(
        return_value=MagicMock(data=[MagicMock(embedding=[0.1] * 1536)])
    )
    pinecone_index = MagicMock()
    pinecone_index.query.return_value = MagicMock(matches=[])
    cohere_client = AsyncMock()

    retriever = RetrieverService(openai_client, pinecone_index, cohere_client)
    sources, latency, cosine_scores = await retriever.retrieve("unknown query")
    assert sources == []
    assert cosine_scores == []
