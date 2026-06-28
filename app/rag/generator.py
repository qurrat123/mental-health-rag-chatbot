from app.rag.llm_client import (
    call_llm,
    get_client,
    MODEL_CONFIGS,
    create_chat_completion,
    strip_thinking_output,
    contains_thinking_leak,
)


def _format_context(retrieved_chunks: list) -> str:
    context_parts = []

    for chunk in retrieved_chunks:
        file_name = chunk.get("metadata", {}).get("file_name", "unknown")
        text = chunk.get("text", "")
        context_parts.append(f"Source: {file_name}\n{text}")

    return "\n\n---\n\n".join(context_parts)


def _source_names(retrieved_chunks: list) -> list:
    source_names = []

    for chunk in retrieved_chunks:
        file_name = chunk.get("metadata", {}).get("file_name", "")
        if file_name and file_name not in source_names:
            source_names.append(file_name)

    return source_names


def _fallback_answer_from_chunks(user_query: str, retrieved_chunks: list) -> str:
    """
    Safe fallback if the 4B model returns empty or unusable output.
    """

    sources = _source_names(retrieved_chunks)
    bullet_lines = []

    for chunk in retrieved_chunks[:4]:
        text = " ".join(chunk.get("text", "").split())
        if not text:
            continue

        sentences = [part.strip() for part in text.split(".") if len(part.strip()) > 30]
        if sentences:
            bullet_lines.append(f"- {sentences[0]}.")

    if not bullet_lines:
        return (
            "The available documents do not provide enough information to answer this question."
        )

    intro = "Here is what the mental health documents say that may help with your question:"
    sources_line = f"Sources: {', '.join(sources)}"

    return f"{intro}\n\n" + "\n".join(bullet_lines) + f"\n\n{sources_line}"


def _needs_fallback(response: str) -> bool:
    if not response:
        return True

    if response in {"`", "-", "*"}:
        return True

    if len(response.strip()) < 80:
        return True

    if contains_thinking_leak(response):
        return True

    return False


def _call_grounded_llm(prompt: str, system_prompt: str) -> str:
    """
    Calls 4B with thinking disabled and strips any leaked reasoning text.
    """

    config = MODEL_CONFIGS["4b"]
    client = get_client("4b")

    response = create_chat_completion(
        client=client,
        model=config["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=700,
        enable_thinking=False,
    )

    raw = (response.choices[0].message.content or "").strip()
    return strip_thinking_output(raw)


def generate_grounded_answer(user_query: str, retrieved_chunks: list) -> str:
    """
    Uses the 4B model to generate a final answer grounded only in retrieved context.
    """

    if not retrieved_chunks:
        return (
            "The available documents do not provide enough information to answer this question."
        )

    context = _format_context(retrieved_chunks)
    sources = _source_names(retrieved_chunks)

    system_prompt = """You are a mental health information assistant.

Use ONLY the document context provided by the user.

Reply directly to the user in plain text.
Do not show analysis, planning, goals, tasks, or reasoning.

Format:
- One short intro sentence
- Four to six bullet points with specific tips from the documents
- Final line: Sources: <file names>
"""

    prompt = f"""User question:
{user_query}

Document context:
{context}

Source files: {", ".join(sources)}

Write the final answer for the user now."""

    response = _call_grounded_llm(prompt=prompt, system_prompt=system_prompt)

    if _needs_fallback(response):
        response = _fallback_answer_from_chunks(user_query, retrieved_chunks)

    return response.strip()


def generate_direct_answer(user_query: str, conversation_history: str = "") -> str:
    """
    Uses the 4B model for short conversational answers when RAG is not required.
    """

    system_prompt = """
You are a friendly mental health support assistant.

Answer simple conversational messages directly and briefly.
Do not provide medical diagnosis or treatment advice.
Keep responses warm and concise.
Do not show reasoning or thinking.
"""

    prompt = f"""
Conversation history:
{conversation_history}

User message:
{user_query}

Reply:
"""

    response = call_llm(
        prompt=prompt,
        model_size="4b",
        system_prompt=system_prompt,
        temperature=0.3,
        max_tokens=200,
    )

    return strip_thinking_output(response).strip()
