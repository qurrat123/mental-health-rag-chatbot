from app.rag.orchestrator import decide_rag_required


test_queries = [
    "hello",
    "thanks",
    "How can I manage stress?",
    "What is mindfulness?",
    "Tell me about rest and mental health.",
    "What is your name?"
]


for query in test_queries:
    decision = decide_rag_required(query)

    print("=" * 70)
    print("User query:", query)
    print("Requires RAG:", decision["requires_rag"])
    print("Reason:", decision["reason"])