import os
import pandas as pd
import plotly.express as px

SCORES = "data/raw/judge_scores.csv"
OUT = "figures"

NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}
ORDER = ["Gemini", "Qwen", "gpt-oss"]

SCORE_COLORS = {"1": "#c0392b", "2": "#e6a09a", "3": "#c8ccd0", "4": "#93c9a0", "5": "#2e8b57"}

judge = pd.read_csv(SCORES)
judge["model"] = judge["model"].map(NAMES)
os.makedirs(OUT, exist_ok=True)

TITLES = {
    "meaning": "Judge: did the answer get the meaning?",
    "key_points": "Judge: did the answer catch the key points?",
}

for column, title in TITLES.items():
    # how many answers got each score, per model
    counts = judge.groupby(["model", column]).size().reset_index(name="answers")

    # turn counts into % of that model's 210 answers
    counts["percent"] = counts["answers"] / counts.groupby("model")["answers"].transform("sum") * 100
    counts[column] = counts[column].astype(int).astype(str)

    # add the average score to each model's label, e.g. "Gemini (avg 3.25)"
    averages = judge.groupby("model")[column].mean()
    labels = {m: f"{m} (avg {averages[m]:.2f})" for m in ORDER}
    counts["model"] = counts["model"].map(labels)

    fig = px.bar(
        counts, y="model", x="percent", color=column, orientation="h",
        color_discrete_map=SCORE_COLORS,
        category_orders={column: ["1", "2", "3", "4", "5"], "model": [labels[m] for m in ORDER]},
        text="percent",
        title=title,
        labels={"percent": "Share of answers (%)", "model": "", column: "Score (1 = worst, 5 = best)"},
    )
    fig.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
    fig.update_layout(barmode="stack", xaxis_range=[0, 100])
    fig.update_traces(textangle=0)
    fig.update_layout(uniformtext_minsize=11, uniformtext_mode="hide")
    fig.write_html(f"{OUT}/judge_{column}_percent.html")

print("saved judge_meaning_percent.html and judge_key_points_percent.html")