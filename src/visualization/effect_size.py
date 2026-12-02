import os
import pandas as pd
import plotly.express as px

RESULTS = "data/processed/statistical_tests.csv"
OUT = "figures"

NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}

results = pd.read_csv(RESULTS)
os.makedirs(OUT, exist_ok=True)

# only the pairwise comparisons have an effect size
pairs = results[results["test"] == "Mann-Whitney"].copy()

# nicer labels, e.g. "Judge key points: Gemini vs Qwen"
for old, new in NAMES.items():
    pairs["comparison"] = pairs["comparison"].str.replace(old, new)
pairs["label"] = pairs["metric"] + ": " + pairs["comparison"]
pairs["result"] = pairs["significant"].map({True: "Significant", False: "Not significant"})

fig = px.scatter(
    pairs, x="effect_size", y="label", color="result",
    color_discrete_map={"Significant": "#c0392b", "Not significant": "#9aa0a6"},
    hover_data={"p_holm": ":.3f", "effect_size": ":.2f", "label": False},
    title="How big is each difference between models? (effect size)",
        labels={"effect_size": "← second model better        effect size        first model better →", "label": "", "result": ""},
)
fig.update_traces(marker=dict(size=12))

# 0.5 = no difference
fig.add_vline(x=0.5, line_dash="dash", line_color="#555")
fig.add_annotation(x=0.5, y=1.06, yref="paper", text="no difference", showarrow=False)

fig.update_layout(xaxis_range=[0.3, 0.7], height=600)
fig.update_yaxes(categoryorder="array", categoryarray=list(pairs["label"])[::-1])
fig.write_html(f"{OUT}/effect_sizes.html")

print("saved effect_sizes.html")