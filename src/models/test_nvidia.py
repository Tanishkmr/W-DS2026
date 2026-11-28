import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("NVIDIA_API_KEY"),
    base_url="https://integrate.api.nvidia.com/v1",
)
for model in client.models.list():
        print(model.id)

# 2. One test question
answer = client.chat.completions.create(
    model="mistralai/mistral-large-4-1t-a52b",
    messages=[{"role": "user", "content": "Explain the lyric 'My heart is low, it's real low, it's so low' in one sentence."}],
    temperature=0,
)
print("\nANSWER:", answer.choices[0].message.content)
