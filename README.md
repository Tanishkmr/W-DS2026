# 🎤 Can LLMs explain rap lyrics like Genius does?

*Web & Data Science 2026 · Politecnico di Milano · Project topic 17: Musical storytelling and community opinions*

On [Genius](https://genius.com), fans annotate rap lyrics line by line. They explain the wordplay, the slang, the samples, and the people and events a line refers to. These annotations are some of the best "close reading" of rap anywhere on the internet.

This project asks a simple question: **how close can large language models get to those community explanations, and does letting an agent search the web bring them closer?**

## The idea

The project has two parts.

In **Part 1**, three free LLMs (**Gemini**, **Qwen** and **gpt-oss**) are given a lyric fragment and nothing else: no artist, no song title, no context. Their explanations are compared with the Genius annotation for the same line, using word-overlap metrics, meaning-based metrics and a second LLM acting as a blind judge. Statistical tests then show which differences between the models are real.

In **Part 2**, the best model from Part 1 becomes the brain of a **LangGraph agent**. Before explaining a line, the agent decides what it needs to know, searches the web for interviews, articles, Wikipedia pages and fan discussions, checks whether it has found enough, and only then writes its explanation. Genius itself is always blocked, since it holds the answers. The same evaluation is then repeated, to see whether the context actually helps.

The project ends with a **listen-along page**: you play a song, and each line's explanation appears as it's sung.

## What Part 1 found

The evaluation covers 210 lyric fragments, 30 each from **Kendrick Lamar, J. Cole, Drake, Tyler, the Creator, Pusha T, Nas and Kanye West**.

The three models turned out to be **statistically similar on most metrics**. Word overlap with Genius is low for everyone (models explain lyrics in their own words), but the explanations are clearly about the right thing: used as a search query, a model's explanation finds the correct Genius annotation among all 210 almost half the time, against 0.5% by chance.

The one difference that survives the statistical tests is that **Gemini catches significantly more of the specific points Genius explains** than the other two. That made it the model for Part 2.

The most interesting pattern is shared by all three: **they usually get the general meaning, but miss the specific reference**, like the song being sampled, the rapper being dissed, or the nickname being used. That's exactly the gap the Part 2 agent tries to close.

🚧 *Part 2 results and the listen-along page are in progress.*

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
│   │   ├── judge.py                 # LLM judge (blind, one judge for all answers)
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

You need Python 3.14 and free API keys for Genius, Gemini, Groq, NVIDIA and Tavily. Nothing runs locally: all models are called through their free API tiers.

```bash
git clone https://github.com/Tanishkmr/W-DS2026.git
cd W-DS2026
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put your keys in a `.env` file in the project folder:

```
GENIUS_ACCESS_TOKEN=...
GEMINI_API_KEY=...
GROQ_API_KEY=...
NVIDIA_API_KEY=...
TAVILY_API_KEY=...
```

Then run the pipeline in order: clean the data and build the evaluation set (`src/data/`), generate the answers (`src/models/`), score and test them (`src/evaluation/`), and run the agent (`src/agent/run_agent.py`). Every long-running script saves as it goes and can be resumed if it stops. Random seeds are fixed (1712, 2411, 6767) and were never changed after seeing results.

## A few honest caveats

Genius is a community reference, not ground truth: a correct explanation that Genius didn't write still gets penalised. The LLM judge is useful but imperfect; a manual check showed it often labels misinterpretations as "made up", so those rates should be read as an upper bound. And 210 lines from seven artists is a
