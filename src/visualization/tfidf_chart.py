import os
import pandas as pd
import plotly.express as px 

SCORES = "data/processed/scores_tfidf.csv"
OUT = "figures"

COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

scores = pd.read_csv(SCORES)
scores["model"] = scores["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

medians = scores.groupby("model")["tfidf"].median().reset_index()

fig = px.bar(
    medians, x="model", y="tfidf", color="model",
    color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
    text_auto=".3f",
    title="TF-IDF similarity per model",
    labels={"model": "", "tfidf": "Median cosine similarity (0 to 1)"},
)
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, yaxis_range=[0, 0.5])
fig.write_html(f"{OUT}/tfidf_scores.html")

print("saved tfidf_scores.html")