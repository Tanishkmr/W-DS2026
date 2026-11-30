import os
import pandas as pd
import plotly.express as px

SCORES = "data/processed/scores_semantic.csv"
OUT = "figures"

COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

scores = pd.read_csv(SCORES)
scores["model"] = scores["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

medians = scores.groupby("model")["word_vectors"].median().reset_index()

fig = px.bar(
    medians, x="model", y="word_vectors", color="model",
    color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
    text_auto=".3f",
    title="Word vector similarity per model (GloVe)",
    labels={"model": "", "word_vectors": "Median cosine similarity (0 to 1)"},
)
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, yaxis_range=[0, 1])
fig.write_html(f"{OUT}/word_vectors_scores.html")

print("saved word_vectors_scores.html")