model_config = {
    # LM Studio default endpoint (running locally, outside Docker).
    # Change "model" to match the exact model name shown in LM Studio's
    # "Local Server" tab (e.g. "lmstudio-community/Meta-Llama-3-8B-Instruct-GGUF").
    "gpt": {
        "base_url": "http://localhost:1234/v1",
        "api_key": "lm-studio",
        "model": "model",  # <-- replace with your loaded model identifier
    },
    "gemini": [],  # Add Gemini API keys here if needed
}
