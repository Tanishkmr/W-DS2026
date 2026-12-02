import os 
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model = "gemini-3.5-flash-lite",
    api_key = os.getenv("GEMINI_API_KEY"),
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/",
    temperature = 0,
)

lyric = "Yeehaw, we outside, whoadie 'bout to kill him off"
artist = "Kendrick Lamar"
song = "Not Like Us"

prompt = f"""You help explain rap lyrics. Before explaining, you can search the web.
Lyric: {lyric}
Artist: {artist}
Song: {song}
Write 2 or 3 short web search queries that would find the context needed to explain this lyric
(people, slang, references, events). Write one query per line, nothing else."""

reply = llm.invoke(prompt)
queries = [q.strip() for q in reply.content.split("\n") if q.strip()]

print(queries)