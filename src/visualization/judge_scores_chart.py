import os
import pandas as pd
import plotly.express as px

SCORES = "data/raw/judge_scores.csv"
OUT = "figures"

COLORS = {"Gemini": "#2a78d6", "Qwen": "#e07b39", "gpt-oss": "#2f9e6e"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

judge = pd.read_csv(SCORES)
judge["model"] = judge["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

TITLES = {
    "meaning": "Judge: did the answer get the meaning? (1 = no, 5 = fully)",
    "key_points": "Judge: did the answer catch the key points? (1 = none, 5 = all)",
}

for column, title in TITLES.items():
    # how many answers got each score, per model
    counts = judge.groupby(["model", column]).size().reset_index(name="answers")

    fig = px.bar(
        counts, x=column, y="answers", color="model", barmode="group",
        color_discrete_map=COLORS, category_orders={"model": list(COLORS)},
        text_auto=True,
        title=title,
        labels={column: "Score given by the judge", "answers": "Number of answers (out of 210)", "model": "Model"},
    )
    fig.update_traces(textposition="outside")
    fig.update_xaxes(dtick=1)
    fig.write_html(f"{OUT}/judge_{column}.html")

print("saved judge_meaning.html and judge_key_points.html")