"""
The Part 2 agent, written step by step so the app can show each step live:

    plan -> search -> check (up to 3 search rounds) -> write

run_agent() is a generator: it hands back one event per step
(plan, search, check, done), so the app can print them as they happen.
explain() runs the whole thing and returns only the final answer.
"""

import json
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

MODEL = "gemini-3.5-flash-lite"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
MAX_ROUNDS = 3            # search rounds, as in Part 2
RESULTS_PER_SEARCH = 5
MAX_SOURCES = 8           # sources kept for the app
# Genius and lyrics-only sites are blocked, so the agent cannot copy the annotation
BLOCKED = ["genius.com", "azlyrics.com", "lyrics.com", "musixmatch.com",
           "songlyrics.com", "lyricsfreak.com", "lyricfind.com"]

# same rules as Part 1, so the answers are comparable
EXPLAIN_RULES = (
    "Explain the meaning of the rap lyrics you are given: wordplay, slang, "
    "references to people, places, songs or events, and what the artist means. "
    "Write one paragraph of 2 to 4 sentences, in English. Do not repeat the lyrics. "
    "Never ask for more text: always give your best interpretation."
)

load_dotenv()
_clients = {}


def clients():
    """Connect only when first needed, so the app still opens if a key is missing."""
    if not _clients:
        _clients["gemini"] = OpenAI(api_key=os.getenv("GEMINI_API_KEY"), base_url=BASE_URL)
        _clients["tavily"] = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return _clients["gemini"], _clients["tavily"]


def ask(prompt, system=None):
    gemini, _ = clients()
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    response = gemini.chat.completions.create(model=MODEL, messages=messages, temperature=0)
    return response.choices[0].message.content.strip()


def read_json(text):
    """Take the first {...} in the model's reply (it sometimes adds ``` around it)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


def song_line(lyric, artist, song):
    return f'Song: "{song}" by {artist}\nLyric: "{lyric}"'


def plan(lyric, artist, song):
    reply = ask(song_line(lyric, artist, song) + "\n\n"
                "Write 2 short web search queries that would find what this lyric refers to "
                "(slang, people, places, samples, events). "
                'Answer only with JSON: {"queries": ["...", "..."]}')
    queries = [q for q in read_json(reply).get("queries", []) if isinstance(q, str) and q.strip()]
    return queries[:2] or [f'{artist} {song} "{lyric}" meaning']


def search(query):
    _, tavily = clients()
    answer = tavily.search(query, max_results=RESULTS_PER_SEARCH, exclude_domains=BLOCKED)
    return answer.get("results", [])


def notes_text(found):
    """The pages found so far, shortened, as text for Gemini."""
    return "\n\n".join(f"[{r.get('title', '')}] {r['url']}\n{(r.get('content') or '')[:600]}"
                       for r in found.values())


def check(lyric, artist, song, found):
    reply = ask(song_line(lyric, artist, song) + "\n\nWeb notes:\n" + notes_text(found) + "\n\n"
                "Do these notes explain what the lyric refers to? If not, write ONE new search query. "
                'Answer only with JSON: {"enough": true or false, "query": "..."}')
    data = read_json(reply)
    return bool(data.get("enough", True)), (data.get("query") or "").strip()


def write(lyric, artist, song, found):
    prompt = (song_line(lyric, artist, song) + "\n\nWeb notes:\n" + notes_text(found) + "\n\n"
              "Explain the lyric. Use the notes when they help; do not state facts you are not sure of.")
    return ask(prompt, system=EXPLAIN_RULES)


def run_agent(lyric, artist, song):
    """Yield one event per step; the last one has the explanation and the sources."""
    start = time.time()
    queries = plan(lyric, artist, song)
    yield {"step": "plan", "queries": queries}

    found = {}  # url -> page, so the same page is not counted twice
    for round_no in range(1, MAX_ROUNDS + 1):
        for query in queries:
            results = search(query)
            for r in results:
                found.setdefault(r["url"], r)
            yield {"step": "search", "round": round_no, "query": query, "results": results}
        if round_no == MAX_ROUNDS:
            break
        enough, new_query = check(lyric, artist, song, found)
        yield {"step": "check", "enough": enough, "query": new_query}
        if enough or not new_query:
            break
        queries = [new_query]

    explanation = write(lyric, artist, song, found)
    sources = [{"href": r["url"], "title": r.get("title", "")} for r in list(found.values())[:MAX_SOURCES]]
    yield {"step": "done", "explanation": explanation, "sources": sources,
           "seconds": round(time.time() - start, 1)}


def explain(lyric, artist, song):
    """Run the whole agent and return only the final answer."""
    for event in run_agent(lyric, artist, song):
        pass
    return event


def baseline(lyric):
    """Gemini with the lyric only, exactly like Part 1 (for the compare button)."""
    return ask(f"Explain these lyrics from a rap song:\n{lyric}", system=EXPLAIN_RULES)
