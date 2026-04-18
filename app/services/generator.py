from typing import List, Tuple

from openai import AsyncOpenAI

from app.models.schemas import Source

SYSTEM_PROMPT = """You are an intelligent enterprise support assistant.
Answer questions ONLY using the provided context. If the answer is not clearly supported by the context, say "I don't have enough information to answer this confidently."
Do not fabricate information. Be concise and precise.
At the end of your response, on a new line, output: CONFIDENCE: <float between 0.0 and 1.0>
"""


def _build_context(sources: List[Source]) -> str:
    parts = []
    for i, src in enumerate(sources, 1):
        parts.append(f"[{i}] (Source: {src.source}, Dept: {src.department})\n{src.chunk_text}")
    return "\n\n".join(parts)


async def generate_answer(
    openai_client: AsyncOpenAI,
    query: str,
    sources: List[Source],
    conversation_history: str,
    model: str = "gpt-4",
) -> Tuple[str, float]:
    context = _build_context(sources)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if conversation_history:
        messages.append({
            "role": "user",
            "content": f"Conversation so far:\n{conversation_history}",
        })
        messages.append({"role": "assistant", "content": "Understood, I have the context."})

    messages.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {query}",
    })

    response = await openai_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=1024,
    )

    full_text = response.choices[0].message.content or ""
    llm_self_score = 0.5

    # Parse confidence from LLM self-assessment
    lines = full_text.strip().split("\n")
    answer_lines = []
    for line in lines:
        if line.strip().startswith("CONFIDENCE:"):
            try:
                llm_self_score = float(line.split(":", 1)[1].strip())
                llm_self_score = min(max(llm_self_score, 0.0), 1.0)
            except ValueError:
                pass
        else:
            answer_lines.append(line)

    answer = "\n".join(answer_lines).strip()
    return answer, llm_self_score
