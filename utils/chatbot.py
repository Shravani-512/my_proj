import requests

API_KEY = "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"

def disease_bot(question):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "openai/gpt-3.5-turbo",
        "messages": [{"role": "user", "content": question}]
    }

    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers,
        json=data
    )
    return r.json()["choices"][0]["message"]["content"]
