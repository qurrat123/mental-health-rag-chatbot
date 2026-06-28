import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


model_servers = {
    "0.8B": {
        "base_url": os.getenv("VLLM_08B_BASE_URL"),
        "api_key": os.getenv("VLLM_08B_API_KEY", "EMPTY"),
    },
    "2B": {
        "base_url": os.getenv("VLLM_2B_BASE_URL"),
        "api_key": os.getenv("VLLM_2B_API_KEY", "EMPTY"),
    },
    "4B": {
        "base_url": os.getenv("VLLM_4B_BASE_URL"),
        "api_key": os.getenv("VLLM_4B_API_KEY", "EMPTY"),
    },
}


for model_size, config in model_servers.items():
    print("=" * 70)
    print(f"Checking {model_size} server")
    print("Base URL:", config["base_url"])

    try:
        client = OpenAI(
            base_url=config["base_url"],
            api_key=config["api_key"],
            default_headers={
                "ngrok-skip-browser-warning": "true"
            }
        )

        models = client.models.list()

        print("Available models:")
        for model in models.data:
            print("-", model.id)

    except Exception as e:
        print("Error connecting to this server:")
        print(e)