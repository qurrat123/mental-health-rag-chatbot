import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

base_url = os.getenv("VLLM_BASE_URL")
api_key = os.getenv("VLLM_API_KEY", "EMPTY")

print("Loaded VLLM_BASE_URL:", base_url)
print("Loaded VLLM_API_KEY:", api_key)

if not base_url:
    raise ValueError("VLLM_BASE_URL is not loaded. Check your .env file location/name.")

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
    default_headers={
        "ngrok-skip-browser-warning": "true"
    }
)

models = client.models.list()

print("\nAvailable models:")
for model in models.data:
    print(model.id)