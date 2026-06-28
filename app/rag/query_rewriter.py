from app.rag.llm_client import call_llm


def rewrite_query(user_query: str, conversation_history: str = "") -> str:
    """
    Uses the 0.8B model to rewrite the user query into a clearer search query.
    """

    system_prompt = """
You are a query rewriting assistant for a RAG system.

Your job is to convert short, unclear, or casual user queries into clear search queries for document retrieval.

Rules:
- Keep the user's original meaning.
- Make the query complete and searchable.
- Use mental health, stress, anxiety, mindfulness, rest, or wellbeing wording when relevant.
- Do not answer the question.
- Do not add unrelated information.
- Return only one clean rewritten query.
- Do not add labels, bullet points, colons, or explanations.

Examples:
User query: what about stress
Rewritten query: What are the causes, effects, and management strategies for stress?

User query: how to relax
Rewritten query: What are effective relaxation techniques for managing stress and improving wellbeing?

User query: rest mental health
Rewritten query: How does rest support mental health and wellbeing?

User query: mindfulness benefits
Rewritten query: What are the benefits of mindfulness for mental health and wellbeing?
"""

    prompt = f"""
Conversation history:
{conversation_history}

Original user query:
{user_query}

Rewritten search query:
"""

    response = call_llm(
        prompt=prompt,
        model_size="0.8b",
        system_prompt=system_prompt,
        temperature=0.0,
        max_tokens=100
    )

    return response.strip()