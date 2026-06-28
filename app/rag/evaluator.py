from app.rag.llm_client import call_llm


def _format_chunks_for_prompt(retrieved_chunks: list) -> str:
    formatted_chunks = []

    for chunk in retrieved_chunks:
        file_name = chunk.get("metadata", {}).get("file_name", "unknown")
        text = chunk.get("text", "")
        formatted_chunks.append(f"[{file_name}]\n{text}")

    return "\n\n---\n\n".join(formatted_chunks)


def evaluate_retrieved_chunks(query: str, retrieved_chunks: list) -> dict:
    """
    Uses the 2B model to decide whether retrieved chunks are relevant to the query.
    """

    if not retrieved_chunks:
        return {
            "is_relevant": False,
            "reason": "No document chunks were retrieved.",
            "selected_chunks": [],
        }

    system_prompt = """
You are a document relevance evaluator for a mental health RAG system.

Your job is to decide whether the retrieved document chunks are useful for answering the user query.

Return only one of these two labels on the first line:
RELEVANT
NOT_RELEVANT

On the second line, give one short reason.

Rules:
- Mark RELEVANT when at least one chunk contains information that can help answer the query.
- Mark NOT_RELEVANT when the chunks are off-topic, too vague, or do not support the query.
- Do not answer the user query.
"""

    chunks_text = _format_chunks_for_prompt(retrieved_chunks)

    prompt = f"""
User query:
{query}

Retrieved document chunks:
{chunks_text}

Decision:
"""

    response = call_llm(
        prompt=prompt,
        model_size="2b",
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=80,
    )

    cleaned_response = response.strip().upper()

    if "NOT_RELEVANT" in cleaned_response:
        is_relevant = False
    elif "RELEVANT" in cleaned_response:
        is_relevant = True
    else:
        is_relevant = False

    reason_lines = response.strip().splitlines()
    reason = reason_lines[1].strip() if len(reason_lines) > 1 else response.strip()

    return {
        "is_relevant": is_relevant,
        "reason": reason,
        "selected_chunks": retrieved_chunks if is_relevant else [],
    }
