import pandas as pd
import plotly.graph_objects as go

MODELS = {"Gemini": "data/raw/answers_gemini.csv",
          "Qwen": "data/raw/answers_qwen.csv",
          "gpt-oss": "data/raw/answers_gptoss20B.csv"}

eval_set = pd.read_csv("data/raw/eval_set.csv")
lengths = {"Genius": eval_set.body.str.split().str.len()}

for name, path in MODELS.items():
    answers = pd.read_csv(path)
    missing = set(eval_set.annotation_id) - set(answers.annotation_id)
    print(f"{name}: {len(answers)} answers, {len(missing)} missing")
    lengths[name] = answers.answer.str.split().str.len()

# Median words per source
medians = {name: int(words.median()) for name, words in lengths.items()}
print("\nMedian words:", medians)

fig = go.Figure(go.Bar(
    x=list(medians.keys()), y=list(medians.values()),
    text=list(medians.values()), textposition="outside",
    marker_color=["#294D61", "#0F969C", "#0F969C", "#0F969C"]))
fig.update_layout(
    title="Median length of the explanations (words)",
    yaxis_title="Median words", plot_bgcolor="white", width=700, height=450)
fig.write_html("figures/answer_lengths.html")
print("Saved figures/answer_lengths.html")