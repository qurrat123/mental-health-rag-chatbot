from app.rag.llm_client import call_llm


def decide_rag_required(user_query: str) -> dict:
    """
    Uses the 0.8B model to decide whether the user query needs RAG retrieval or not.
    """

    system_prompt = """
You are a RAG orchestrator.

Your job is to decide whether a user query needs document retrieval.

Return only one of these two labels:
RAG_REQUIRED
NO_RAG_REQUIRED

Use RAG_REQUIRED when:
- The user asks about mental health, stress, anxiety, mindfulness, wellbeing, rest, or document-based information.
- The answer should be grounded in the uploaded documents.
- The user asks for explanation, guidance, symptoms, causes, strategies, or recommendations.

Use NO_RAG_REQUIRED when:
- The user is greeting you.
- The user says thanks.
- The user asks a simple conversational question.
- The query does not need document context.
"""

    prompt = f"""
User query:
{user_query}

Decision:
"""

    response = call_llm(
        prompt=prompt,
        model_size="0.8b",
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=20
    )

    cleaned_response = response.strip().upper()

    if "RAG_REQUIRED" in cleaned_response:
        return {
            "requires_rag": True,
            "reason": "The query needs document retrieval."
        }

    return {
        "requires_rag": False,
        "reason": "The query can be answered without document retrieval."
    }