import os
import requests

user_message = "can you tell me about black hole in 3 to 4 lines"

request_message = {"message": user_message}

url = os.getenv("WEBHOOK_URL", "").strip()
if not url:
    raise RuntimeError("WEBHOOK_URL environment variable is required to invoke webhook.py.")

response = requests.post(url, json=request_message, timeout=10)
response.raise_for_status()

print(response.status_code)
print(response.json())