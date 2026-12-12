<div align="center">

# 🎤 Can LLMs explain rap lyrics like Genius does?

**Evaluating LLMs and a web-search agent on rap lyric explanations**

![Politecnico di Milano](https://img.shields.io/badge/Politecnico_di_Milano-Web_%26_Data_Science_2026-005A9C)
![Topic](https://img.shields.io/badge/Topic_-Musical_storytelling_%26_community_opinions-6B4FBB)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-flash--lite-4285F4?logo=google&logoColor=white)
![Tavily](https://img.shields.io/badge/Tavily-web_search-0F766E)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

</div>

We compare how three LLMs (Gemini, Qwen, gpt-oss) explain rap lyrics against the community annotations on [Genius](https://genius.com), then build a LangGraph agent that searches the web for context before explaining a line. The project ends with **Bar for Bar**, a listen-along app that shows each line's explanation while the song plays.

The full method and results are in the [technical report](reports/team6_technical_report.pdf).

## How the agent works

```
  lyric + artist + song
            │
            ▼
     ┌─────────────┐
     │    plan     │   Gemini decides what it needs to look up
     └──────┬──────┘
            ▼
     ┌─────────────┐
     │   search    │   web search via Tavily (genius.com always blocked)
     └──────┬──────┘
            ▼
     ┌─────────────┐   not enough
     │    check    │ ───────────────► back to search (max 3 rounds)
     └──────┬──────┘
            │ enough
            ▼
     ┌─────────────┐
     │    write    │   Gemini, with the same instructions as Part 1
     └──────┬──────┘
            ▼
       explanation
```

## Project structure

```
W-DS2026/
├── src/
│   ├── data/            download, clean and sample songs and annotations
│   ├── models/          the three models explain the lyrics
│   ├── evaluation/      metrics and LLM judge
│   ├── analysis/        statistical tests
│   ├── agent/           Part 2: the web-search agent
│   ├── visualization/   charts
│   └── app/             Bar for Bar
├── notebooks/           data exploration
├── figures/             all charts
└── data/                raw, processed and app data
```

## Installation

```bash
git clone https://github.com/Tanishkmr/W-DS2026.git
cd W-DS2026
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Add your API keys to a `.env` file in the project folder:

```
GENIUS_ACCESS_TOKEN=...
GEMINI_API_KEY=...
GROQ_API_KEY=...
NVIDIA_API_KEY=...
TAVILY_API_KEY=...
```

## Running

From the project folder, run the scripts in order: `src/data/` → `src/models/` → `src/evaluation/` → `src/analysis/` → `src/agent/run_agent.py` → `src/visualization/`.

To run the app:

```bash
python src/app/prepare_songs.py --list   # save the lyrics, print the line numbers
python src/app/prepare_songs.py          # explain the lines chosen in LINES
streamlit run src/app/app.py             # open the app
```

## Download the data

Lyrics and annotations are copyrighted, so they're not included here; the scripts download them with your own Genius token.
From the project folder, run these in order. They download the songs and their Genius annotations and produce the cleaned file `data/raw/annotations_clean.csv`.

```bash
python src/data/collect_songs.py         # all songs of the 7 artists from the Genius API
python src/data/clean_songs.py           # remove copies, non-songs and duplicates
python src/data/select_songs.py          # draw the 232 study songs (fixed seed)
python src/data/collect_annotations.py   # download the annotations of those songs
python src/data/clean_annotations.py     # clean them -> data/raw/annotations_clean.csv
```

## The app

**Bar for Bar** is a Streamlit app with three pages:

- **Listen along**: the song plays, the lyrics follow it, and each explained line shows the agent's explanation with its sources. *Ask the agent live* runs the agent on any line in real time.
- **Part 1: results**: every chart of the evaluation, in order, each with a short explanation.
- **Part 2: the agent**: the agent compared with Gemini alone.

The optional visualization website is built into the app, so there's nothing extra to install. Start the app with `streamlit run src/app/app.py` and pick **Part 1: results** or **Part 2: the agent** from the page selector at the top. All charts are interactive and made with Plotly.

<div align="center">

*Made by Tanish Kumar · [@Tanishkmr](https://github.com/Tanishkmr)*

</div>
