import os
import re
import time
from typing import TypedDict

from ddgs import DDGS
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
PAUSE = 7         
MAX_ROUNDS = 3     
BLOCKED = ["genius.com","intellectual"]  # our reference answers: the agent must never see them

# same writing instructions as Part 1, so the only difference is the context
INSTRUCTIONS = (
    "You explain song lyrics. Explain the meaning of the lyrics you are given: wordplay, slang, "
    "references to people, places, songs or events, and what the artist means. Write one short "
    "paragraph of 2 to 4 sentences, in English. Do not repeat the lyrics. Even if the lyrics are "
    "short or incomplete, always give your best interpretation; never ask for more text."
)

llm = ChatOpenAI(
    model=MODEL,
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    temperature=0,
)


# ---------- helpers ----------
def ask(messages):
    """Send a message to Gemini, wait a bit to respect the free limits, return the text."""
    time.sleep(PAUSE)
    return llm.invoke(messages).content


def web_search(query, max_results=5):
    """DuckDuckGo search with Genius blocked twice: in the query and in a filter.
    If DuckDuckGo fails or finds nothing, try once more, then return no results instead of crashing."""
    results = []
    for attempt in range(2):
        try:
            results = DDGS().text(f"{query} -site:genius.com", max_results=max_results)
            break
        except Exception as error:
            print(f"   search failed ({error}) for: {query}")
            results = []
            time.sleep(3)  # wait a bit before trying again
    kept = []
    for r in results:
        blocked = False
        for b in BLOCKED:
            if b in r["href"]:
                blocked = True
        if not blocked:
            kept.append(r)
    return kept


def clean_queries(reply, limit=3):
    """Turn Gemini's reply into a clean list of search queries."""
    queries = []
    for line in reply.split("\n"):
        line = line.strip()
        line = re.sub(r"^(\d+[.)]|[-*•])\s*", "", line)  # remove "1." "2)" "-" "*" at the start
        if not line or line.endswith(":"):  # skip empty lines and intros like "Here are queries:"
            continue
        queries.append(line)
    return queries[:limit]  


def snippets_text(results):
    """All search results as readable text, one line per page."""
    return "\n".join(f"- {r['title']}: {r['body']}" for r in results)


# ---------- the notebook passed between steps ----------
class State(TypedDict):
    lyric: str
    artist: str
    song: str
    queries: list      # searches still to run
    searched: list     # every search already run (kept for the report)
    results: list      # everything found so far
    rounds: int        # how many search rounds were done
    enough: bool       # does Gemini think it has enough context?
    explanation: str   # the final answer


# ---------- the steps (nodes) ----------
def plan(state):
    prompt = (
        "You help explain rap lyrics. Before explaining, you can search the web.\n"
        f"Lyric: {state['lyric']}\nArtist: {state['artist']}\nSong: {state['song']}\n\n"
        "Write 2 or 3 short web search queries that would find the context needed to explain this "
        "specific line: people it mentions, songs it samples or quotes, slang, events. "
        "Write one query per line, nothing else."
    )
    queries = clean_queries(ask(prompt))
    if not queries:  # safety net: if Gemini gave nothing usable, search the song itself
        queries = [f"{state['artist']} {state['song']} meaning"]
    return {"queries": queries}


def search(state):
    results = list(state["results"])
    seen = {(r["href"], r["body"]) for r in results}  # link + text pairs we already have
    for query in state["queries"]:
        for r in web_search(query):
            key = (r["href"], r["body"])
            if key not in seen:  # skip only if the same link AND the same text
                results.append(r)
                seen.add(key)
        time.sleep(1)  # be gentle with DuckDuckGo
    return {
        "results": results,
        "searched": state["searched"] + state["queries"],
        "rounds": state["rounds"] + 1,
        "queries": [],
    }


def check(state):
    prompt = (
        f"Lyric: {state['lyric']}\nArtist: {state['artist']}\nSong: {state['song']}\n\n"
        f"Web search results so far:\n{snippets_text(state['results'])}\n\n"
        "Do these results explain THIS specific line: its references (people, songs it samples or "
        "quotes, events), its slang and its wordplay? Results about the song in general are not enough.\n"
        "If they do, reply with exactly: ENOUGH\n"
        "If not, reply with 1 or 2 new, more specific search queries about what is still unclear "
        "(for example a sample, a name or a slang word), one per line, nothing else."
    )
    reply = ask(prompt)
    if reply.strip().upper().startswith("ENOUGH"):
        return {"enough": True}
    queries = clean_queries(reply, limit=2)
    if not queries:  # Gemini said "not enough" but gave no usable search: stop searching
        return {"enough": True}
    return {"enough": False, "queries": queries}


def write(state):
    question = (
        f"Artist: {state['artist']}\nSong: {state['song']}\n\n"
        f"Web search results (use them only if relevant):\n{snippets_text(state['results'])}\n\n"
        f"Explain these lyrics from a rap song:\n{state['lyric']}"
    )
    reply = ask([("system", INSTRUCTIONS), ("human", question)])
    return {"explanation": reply.strip()}


# ---------- the arrows (edges) ----------
def route(state):
    """The decision that makes it an agent: search again, or write?"""
    if state["enough"] or state["rounds"] >= MAX_ROUNDS:
        return "write"
    return "search"


graph = StateGraph(State)
graph.add_node("plan", plan)
graph.add_node("search", search)
graph.add_node("check", check)
graph.add_node("write", write)

graph.add_edge(START, "plan")
graph.add_edge("plan", "search")
graph.add_edge("search", "check")
graph.add_conditional_edges("check", route, {"search": "search", "write": "write"})
graph.add_edge("write", END)

app = graph.compile()


def explain(lyric, artist, song):
    """Run the whole agent on one lyric and return the final notebook."""
    start = {
        "lyric": lyric, "artist": artist, "song": song,
        "queries": [], "searched": [], "results": [],
        "rounds": 0, "enough": False, "explanation": "",
    }
    return app.invoke(start)


# ---------- test on one lyric ----------
if __name__ == "__main__":
    final = explain(
        "Have you lost your mind? Tell me when you think we crossed the line",
        "Kanye West",
        "Hell of a Life",
    )

    print("search rounds:", final["rounds"])
    print("searches run:")
    for q in final["searched"]:
        print(" -", q)
    print("pages found:", len(final["results"]))
    for r in final["results"]:
        print(" -", r["href"])
    print("\nEXPLANATION:\n" + final["explanation"])