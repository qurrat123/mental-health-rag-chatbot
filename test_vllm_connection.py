from app.rag.llm_client import call_llm


prompt = "Explain RAG in 3 simple bullet points."

response = call_llm(prompt)

print("Model response:")
print(response)