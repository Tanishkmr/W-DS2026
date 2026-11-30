import os
import pandas as pd
import plotly.express as px

SCORES = "data/processed/scores_lexical.csv"
OUT = "figures"


COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e", "Random chance": "#9aa0a6"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

scores = pd.read_csv(SCORES)
scores["model"] = scores["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

# share of lyrics where the correct Genius annotation came first, in %
top1 = scores.groupby("model")["bm25_top1"].mean().reset_index()
top1["bm25_top1"] = top1["bm25_top1"] * 100

# random chance: picking 1 of 210 annotations blindly
chance = pd.DataFrame({"model": ["Random chance"], "bm25_top1": [100 / 210]})
top1 = pd.concat([top1, chance])

fig = px.bar(
    top1, x="model", y="bm25_top1", color="model",
    color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
    text_auto=".1f",
    title="BM25 search test: correct annotation ranked first",
    labels={"model": "", "bm25_top1": "Lyrics where it ranked first (%)"},
)
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, yaxis_range=[0, 100])
fig.write_html(f"{OUT}/bm25_top1.html")

print("saved bm25_top1.html")