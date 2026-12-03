import os
import re
import time
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from tavily import TavilyClient

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
PAUSE = 7          # seconds between Gemini calls (free tier, same as Part 1)
MAX_ROUNDS = 3     # at most 3 rounds of searching per lyric (2 + 1 + 1 = 4 searches max)

BLOCKED = [
    "genius.com", "intellectual",  # Genius and its copies: our reference answers
    # lyrics-only sites: they repeat the lyric and never explain it
    "azlyrics", "songlyrics", "lyrics.com", "lyricsmania", "oldielyrics", "elyrics",
    "lyrics.az", "motolyrics", "lyricsfeast", "lyricspool", "lyricsweb", "letras.com",
    "plyric", "youlyric", "lyricstranslate",
    # social media profiles and posts: no explanations, mostly noise
    "linkedin.com", "facebook.com",
]

# what lyric explanations usually need
WHAT_TO_LOOK_FOR = (
    "Look for whatever this specific line needs to be understood: who or what it refers to, "
    "the meaning of any unusual words, and the background of the song."
)

# where good context usually is, and how much to trust it
WHERE_TO_LOOK = (
    "Good places to look: interviews and podcasts where the artist talks about the song, "
    "music press articles and reviews (e.g. Complex, XXL, Rolling Stone, Pitchfork, Billboard), "
    "Wikipedia for facts about the song and album, WhoSampled for samples, "
    "Urban Dictionary for slang, and Reddit fan discussions. "
    "To aim a search at one of these, add a word like interview, podcast, reddit or the site name. "
    "Reddit and Urban Dictionary are opinions from fans: useful hints, not facts."
)

# how every search query should look
QUERY_RULES = (
    "Use 3 to 6 plain words per query, no quotation marks, and do not use the words "
    "lyrics, genius or annotations."
)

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

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# ---------- helpers ----------
def ask(messages):
    """Send a message to Gemini, wait a bit to respect the free limits, return the text."""
    time.sleep(PAUSE)
    return llm.invoke(messages).content


def web_search(query, max_results=8):
    """Tavily search with Genius blocked twice (excluded in the search and in a filter)
    and lyrics-only sites filtered out. If the search fails, try up to 3 times,
    then return no results instead of crashing."""
    found = []
    for attempt in range(3):
        try:
            response = tavily.search(query, max_results=max_results, exclude_domains=["genius.com"])
            found = response["results"]
            break
        except Exception as error:
            print(f"   search failed (try {attempt + 1}/3: {error}) for: {query}")
            time.sleep(3 * (attempt + 1))  # wait 3, then 6, then 9 seconds
    kept = []
    for r in found:
        # our usual format: title, href (link), body (snippet)
        page = {"title": r["title"], "href": r["url"], "body": r["content"]}
        blocked = False
        for b in BLOCKED:
            if b in page["href"]:
                blocked = True
        if not blocked:
            kept.append(page)
    return kept


def clean_queries(reply, limit):
    """Turn Gemini's reply into a clean list of search queries."""
    queries = []
    for line in reply.split("\n"):
        line = line.strip()
        line = re.sub(r"^(\d+[.)]|[-*•])\s*", "", line)  # remove "1." "2)" "-" "*" at the start
        line = line.replace('"', "").replace("“", "").replace("”", "").strip()  # no exact-phrase quotes
        if not line or line.endswith(":"):  # skip empty lines and intros like "Here are queries:"
            continue
        queries.append(line)
    return queries[:limit]  # never more than `limit` searches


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
        f"{WHAT_TO_LOOK_FOR}\n{WHERE_TO_LOOK}\n"
        "Write 2 short web search queries that would find the context needed to explain this "
        f"specific line. {QUERY_RULES} Write one query per line, nothing else."
    )
    queries = clean_queries(ask(prompt), limit=2)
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
        "Do these results explain THIS specific line: what it refers to, its unusual words and "
        "its wordplay? Results about the song in general are not enough.\n"
        "If they do, reply with exactly: ENOUGH\n"
        "If not, reply with 1 new, more specific search query about what is still unclear. "
        f"{WHAT_TO_LOOK_FOR} {WHERE_TO_LOOK} {QUERY_RULES} "
        "Write only the query, nothing else."
    )
    reply = ask(prompt)
    if reply.strip().upper().startswith("ENOUGH"):
        return {"enough": True}
    queries = clean_queries(reply, limit=1)
    if not queries:  # Gemini said "not enough" but gave no usable search: stop searching
        return {"enough": True}
    return {"enough": False, "queries": queries}

def write(state):
    question = (
        f"Song by: {state['artist']} (the line may be rapped by a featured artist)\nSong: {state['song']}\n\n"
        "Web search results (use them only if relevant; fan comments from Reddit or forums "
        f"are opinions, not facts):\n{snippets_text(state['results'])}\n\n"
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
    print("sources read:", len(final["results"]))
    for r in final["results"]:
        print(f" - {r['title']}\n   {r['href']}")
    print("\nEXPLANATION:\n" + final["explanation"])