# 🎤 Can LLMs explain rap lyrics like Genius does?

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-flash--lite-4285F4?logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

*Web & Data Science 2026 · Politecnico di Milano · Topic 17*

We compare how three LLMs (Gemini, Qwen, gpt-oss) explain rap lyrics against the community annotations on [Genius](https://genius.com), then build a LangGraph agent that searches the web for context before explaining a line. The project ends with a listen-along page that shows each line's explanation while the song plays.

The full method and results are in the project report.

## How the agent works

```mermaid
flowchart LR
    A([Lyric + artist + song]) --> P[plan]
    P --> S[search the web]
    S --> C{enough context?}
    C -- no --> S
    C -- yes --> W[write explanation]
    W --> E([Explanation])
```

Gemini decides what to search for and when it knows enough. Genius is always blocked, since it holds the reference answers.

## Project structure

```
W-DS2026/
├── README.md                        # This file
├── requirements.txt                 # Python libraries
├── .env                             # API keys (not in the repo)
├── src/
│   ├── data/                        # Collecting and cleaning the Genius data
│   │   ├── clean_songs.py           # Cleans the song list
│   │   ├── clean_annotations.py     # Removes junk, low-voted and duplicate annotations
│   │   └── make_eval_set.py         # Samples the 210 evaluation lyrics
│   ├── models/                      # Part 1: the LLMs explain the lyrics
│   │   ├── generate_gemini.py       # Gemini answers
│   │   ├── generate_qwen.py         # Qwen answers
│   │   └── generate_gptoss.py       # gpt-oss answers
│   ├── evaluation/                  # Scoring the explanations
│   │   ├── lexical_scores.py        # ROUGE, BLEU and BM25
│   │   ├── tfidf_scores.py          # TF-IDF similarity
│   │   ├── semantic_scores.py       # Word vectors and Sentence-BERT
│   │   ├── judge.py                 # LLM judge
│   │   ├── judge_check_*.py         # Manual check of the judge
│   │   └── compare_models.py        # Statistical tests between the models
│   ├── agent/                       # Part 2: the LangGraph agent
│   │   ├── agent.py                 # The graph: plan, search, check, write
│   │   ├── run_agent.py             # Runs the agent on the 210 lyrics
│   │   └── dev_test.py              # Tests on lyrics outside the evaluation set
│   ├── analysis/                    # Answer lengths and other checks
│   └── visualization/               # One script per chart
├── notebooks/                       # Data exploration
├── figures/                         # Interactive charts (HTML)
└── data/
    ├── raw/                         # Lyrics, annotations, answers (not in the repo)
    └── processed/                   # Scores and test results
```

## Installation and execution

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

Then run the scripts in order: `src/data/` → `src/models/` → `src/evaluation/` → `src/agent/run_agent.py`.

## Notes

Lyrics and annotations are copyrighted, so they're not included here; the scripts download them with your own Genius token. This project was developed with the help of an AI assistant (Claude), as documented in the AI-use journal.

---

*Made by Tanish Kumar ([@Tanishkmr](https://github.com/Tanishkmr))*
