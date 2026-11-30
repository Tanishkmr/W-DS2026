import os
import pandas as pd
import plotly.express as px

SCORES = "data/processed/scores_lexical.csv"
OUT = "figures"

COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

scores = pd.read_csv(SCORES)
scores["model"] = scores["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

# chart 1: ROUGE-1, ROUGE-2, ROUGE-L
means = scores.groupby("model")[["rouge1", "rouge2", "rougeL"]].mean().reset_index()
long = means.melt(id_vars="model", var_name="metric", value_name="score")
long["metric"] = long["metric"].map({"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L"})

fig = px.bar(
    long, x="metric", y="score", color="model", barmode="group",
    color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
    text_auto=".3f",
    title="ROUGE F1 per model",
    labels={"metric": "", "score": "Mean F1 score (0 to 1)", "model": "Model"},
)
fig.update_traces(textposition="outside")
fig.update_layout(yaxis_range=[0, 0.5])
fig.write_html(f"{OUT}/rouge_scores.html")

# chart 2: BLEU (0-100 scale, so it gets its own chart)
bleu = scores.groupby("model")["bleu"].mean().reset_index()

fig = px.bar(
    bleu, x="model", y="bleu", color="model",
    color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
    text_auto=".2f",
    title="BLEU per model",
    labels={"model": "", "bleu": "Mean BLEU (0 to 100)"},
)
fig.update_traces(textposition="outside")
fig.update_layout(showlegend=False, yaxis_range=[0, 5])
fig.write_html(f"{OUT}/bleu_scores.html")

print("saved rouge_scores.html and bleu_scores.html")