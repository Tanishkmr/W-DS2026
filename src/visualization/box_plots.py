import os
import pandas as pd
import plotly.express as px

LEXICAL = "data/processed/scores_lexical.csv"
TFIDF = "data/processed/scores_tfidf.csv"
SEMANTIC = "data/processed/scores_semantic.csv"
OUT = "figures"

COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

# put all scores side by side: one row per lyric + model
scores = pd.read_csv(LEXICAL)
scores = scores.merge(pd.read_csv(TFIDF), on=["annotation_id", "model"])
scores = scores.merge(pd.read_csv(SEMANTIC), on=["annotation_id", "model"])
scores["model"] = scores["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

METRICS = {
    "rouge1": "ROUGE-1 F1",
    "tfidf": "TF-IDF similarity",
    "word_vectors": "Word vector similarity (GloVe)",
    "sentence_embed": "Sentence-BERT similarity",
}

for column, name in METRICS.items():
    fig = px.box(
        scores, x="model", y=column, color="model",
        color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
        points="all",                    # show every single answer as a dot
        hover_data=["annotation_id"],    # hover a dot to see which lyric it is
        title=f"Distribution of {name} scores (210 lyrics per model)",
        labels={"model": "", column: f"{name} (0 to 1)"},
    )
    fig.update_layout(showlegend=False, yaxis_range=[0, 1])
    fig.write_html(f"{OUT}/distribution_{column}.html")

print("saved 4 distribution charts")