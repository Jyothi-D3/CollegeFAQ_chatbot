import os
from dotenv import load_dotenv
load_dotenv()

from google import genai
client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))

# Test chat only (skip embedding)
response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents="Say hello in one word."
)
print("Chat works:", response.text)
