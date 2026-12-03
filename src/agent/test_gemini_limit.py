import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

try:
    reply = client.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": "Say OK"}],
    )
    print("works:", reply.choices[0].message.content)
except Exception as error:
    print(error)
    print(getattr(error, "body", None))                       # details, if any
    print(getattr(getattr(error, "response", None), "text", None))  # raw reply from Google