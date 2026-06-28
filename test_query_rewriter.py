from app.rag.query_rewriter import rewrite_query


test_queries = [
    "what about stress",
    "how to relax",
    "tell me about anxiety",
    "rest mental health",
    "mindfulness benefits"
]


for query in test_queries:
    rewritten_query = rewrite_query(query)

    print("=" * 70)
    print("Original query:", query)
    print("Rewritten query:", rewritten_query)