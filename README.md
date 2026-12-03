<div align="center">

# 🎤 Can LLMs explain rap lyrics like Genius does?

**Evaluating LLMs and a web-search agent on rap lyric explanations**

![Politecnico di Milano](https://img.shields.io/badge/Politecnico_di_Milano-Web_%26_Data_Science_2026-005A9C)
![Topic 17](https://img.shields.io/badge/Topic_17-Musical_storytelling_%26_community_opinions-6B4FBB)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Gemini](https://img.shields.io/badge/Gemini-flash--lite-4285F4?logo=google&logoColor=white)
![Tavily](https://img.shields.io/badge/Tavily-web_search-0F766E)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

</div>

We compare how three LLMs (Gemini, Qwen, gpt-oss) explain rap lyrics against the community annotations on [Genius](https://genius.com), then build a LangGraph agent that searches the web for context before explaining a line. The project ends with a listen-along page that shows each line's explanation while the song plays.

The full method and results are in the project report.

## How the agent works

```mermaid
flowchart LR
    IN(["🎤 Lyric · artist · song"]):::io
    PLAN["🧠 Plan<br/>what do I need to know?"]:::llm
    SEARCH["🔎 Search the web<br/>interviews · press · Wikipedia · Reddit"]:::tool
    CHECK{"🤔 Enough<br/>context?"}:::decision
    WRITE["✍️ Write<br/>same instructions as Part 1"]:::llm
    OUT(["💬 Explanation"]):::io
    GENIUS[("🚫 genius.com<br/>always blocked")]:::blocked

    IN --> PLAN --> SEARCH --> CHECK
    CHECK -->|"no: search again (max 3 rounds)"| SEARCH
    CHECK -->|yes| WRITE --> OUT
    SEARCH -.-x|never| GENIUS

    classDef io fill:#1f2937,stroke:#9ca3af,color:#f9fafb
    classDef llm fill:#4285F4,stroke:#1a56c4,color:#ffffff
    classDef tool fill:#0F766E,stroke:#115e59,color:#ffffff
    classDef decision fill:#f59e0b,stroke:#b45309,color:#111111
    classDef blocked fill:#ef4444,stroke:#991b1b,color:#ffffff
```

Gemini decides what to search for and when it knows enough; the code enforces the rules.

## Project structure

```
W-DS2026/
├── README.md                       
├── requirements.txt                
├── .env                            
├── src/
│   ├── data/                        
│   │   ├── clean_songs.py          
│   │   ├── clean_annotations.py     
│   │   └── make_eval_set.py         
│   ├── models/                      
│   │   ├── generate_gemini.py      
│   │   ├── generate_qwen.py         
│   │   └── generate_gptoss.py      
│   ├── evaluation/                  
│   │   ├── lexical_scores.py      
│   │   ├── tfidf_scores.py         
│   │   ├── semantic_scores.py       
│   │   ├── judge.py                 
│   │   ├── judge_check_*.py      
│   │   └── compare_models.py        
│   ├── agent/                      
│   │   ├── agent.py                 
│   │   ├── run_agent.py             
│   │   └── dev_test.py             
│   ├── analysis/                    
│   └── visualization/               
├── notebooks/                       
├── figures/                         
└── data/
    ├── raw/                         
    └── processed/                  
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

<div align="center">

*Made by Tanish Kumar · [@Tanishkmr](https://github.com/Tanishkmr)*

</div>
