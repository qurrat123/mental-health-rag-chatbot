from app.rag.llm_client import call_llm


test_prompt = "Explain what stress is in one simple sentence."

models = ["0.8b", "2b", "4b"]

for model_size in models:
    print("=" * 70)
    print(f"Testing model: {model_size}")

    max_tokens = 80

    if model_size == "4b":
        max_tokens = 400

    response = call_llm(
        prompt=test_prompt,
        model_size=model_size,
        system_prompt="You are a helpful assistant. Keep the answer short.",
        temperature=0.2,
        max_tokens=max_tokens
    )

    print("Response:")
    print(response)