import pytest
from unittest.mock import AsyncMock, MagicMock

from app.services.generator import generate_answer
from app.models.schemas import Source


def make_source(text: str) -> Source:
    return Source(
        doc_id="doc-001",
        source="docs/test.pdf",
        doc_type="faq",
        department="support",
        score=0.90,
        chunk_text=text,
    )


@pytest.mark.asyncio
async def test_generate_answer_parses_confidence():
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content="You can reset your password from Settings > Security.\nCONFIDENCE: 0.92"
                    )
                )
            ]
        )
    )

    sources = [make_source("Go to Settings > Security to reset your password.")]
    answer, confidence = await generate_answer(mock_client, "How do I reset my password?", sources, "")

    assert "Settings" in answer
    assert confidence == pytest.approx(0.92)
    assert "CONFIDENCE" not in answer


@pytest.mark.asyncio
async def test_generate_answer_defaults_confidence_on_parse_fail():
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=MagicMock(
            choices=[MagicMock(message=MagicMock(content="I don't know."))]
        )
    )

    sources = [make_source("Some context.")]
    answer, confidence = await generate_answer(mock_client, "What is X?", sources, "")
    assert confidence == 0.5
