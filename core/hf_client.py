"""
core/hf_client.py
=================
AUTO-ROUTING FIX: Lets Hugging Face pick the active model to prevent 404s.
"""

import os
from huggingface_hub import InferenceClient

def generate_response(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is missing. Please add it to your .env file.")

    # By NOT providing a model name, HF automatically routes to the recommended, 
    # highly-available default model. This prevents 404 errors entirely.
    client = InferenceClient(token=token)
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt[:4000]} # Safe truncation
    ]
    
    try:
        response = client.chat_completion(
            messages=messages, 
            max_tokens=max_tokens, 
            temperature=0.1
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        raise RuntimeError(f"HF API Error: {exc}") from exc