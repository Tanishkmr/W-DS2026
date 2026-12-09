"""
All final charts for the report and the slides, in one consistent style.

Run from the project folder:
    python src/visualization/final_charts.py

Saves each chart to figures/final/<name>.html, plus one page with every chart and
a short "why this chart / how to read it" note: figures/final/all_charts.html
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.stats.proportion import proportion_confint

OUT = "figures/final"
SEED = 1712  # fixed, for the bootstrap confidence intervals

# Okabe-Ito palette: designed to stay distinguishable for colour-blind readers
COLORS = {"Gemini": "#0072B2", "Qwen": "#E69F00", "gpt-oss": "#009E73", "Agent": "#CC79A7", "Genius": "#7F7F7F"}
NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss", "agent": "Agent"}
PART1 = ["Gemini", "Qwen", "gpt-oss"]
ALL = ["Gemini", "Qwen", "gpt-oss", "Agent"]

# judge scores 1-5: diverging (orange = bad, grey = middle, blue = good), colour-blind safe
SCORE_COLORS = {1: "#D55E00", 2: "#F2B58C", 3: "#CFCFCF", 4: "#9CC8E6", 5: "#0072B2"}

rng = np.random.default_rng(SEED)
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- helpers
def style(fig, title, subtitle, height=480):
    """One look for every chart: white background, same font, title + one-line subtitle."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:#666'>{subtitle}</span>",
                   x=0.01, xanchor="left"),
        font=dict(family="Inter, Arial, sans-serif", size=14, color="#222"),
        height=height,
        margin=dict(l=90, r=30, t=100, b=70),
        legend=dict(orientation="h", y=-0.18, x=0),
    )
    return fig


def mean_ci(values, n_boot=2000):
    """Mean and 95% bootstrap confidence interval (resample the lyrics 2000 times)."""
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boot = v[idx].mean(axis=1)
    return v.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def as_bool(series):
    return series.astype(str).str.lower().isin(["true", "1", "1.0"])


# ---------------------------------------------------------------- data
eval_set = pd.read_csv("data/raw/eval_set.csv")

judge = pd.concat([pd.read_csv("data/raw/judge_scores.csv"),
                   pd.read_csv("data/raw/judge_scores_agent.csv")])
judge["model"] = judge["model"].map(NAMES)
judge["made_up"] = as_bool(judge["made_up"])
judge = judge.merge(eval_set[["annotation_id", "artist"]], on="annotation_id")

scores = (pd.read_csv("data/processed/scores_lexical.csv")[["annotation_id", "model", "rouge1"]]
          .merge(pd.read_csv("data/processed/scores_tfidf.csv")[["annotation_id", "model", "tfidf"]],
                 on=["annotation_id", "model"])
          .merge(pd.read_csv("data/processed/scores_semantic.csv")[["annotation_id", "model", "sentence_embed"]],
                 on=["annotation_id", "model"]))
scores["model"] = scores["model"].map(NAMES)

answers_agent = pd.read_csv("data/raw/answers_agent.csv")
answer_files = {"Gemini": "data/raw/answers_gemini.csv", "Qwen": "data/raw/answers_qwen.csv",
                "gpt-oss": "data/raw/answers_gptoss20B.csv", "Agent": "data/raw/answers_agent.csv"}

figures = []  # (file name, figure, why this chart, how to read it)


# ---------------------------------------------------------------- 1. means with 95% CI
metrics = [("ROUGE-1", scores, "rouge1", PART1), ("TF-IDF", scores, "tfidf", PART1),
           ("Sentence-BERT", scores, "sentence_embed", PART1),
           ("Judge: meaning", judge, "meaning", ALL), ("Judge: key points", judge, "key_points", ALL)]
fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[m[0] for m in metrics],
                    shared_yaxes=True, horizontal_spacing=0.04)
for col, (name, df, column, groups) in enumerate(metrics, start=1):
    for g in groups:
        m, lo, hi = mean_ci(df.loc[df["model"] == g, column])
        fig.add_trace(go.Scatter(
            x=[m], y=[g], mode="markers", marker=dict(size=12, color=COLORS[g]),
            error_x=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo], thickness=2, width=6),
            name=g, showlegend=False,
            hovertemplate=f"{g}<br>mean %{{x:.3f}}<br>95% CI {lo:.3f}–{hi:.3f}<extra>{name}</extra>"), row=1, col=col)
fig.update_yaxes(categoryorder="array", categoryarray=ALL[::-1])
style(fig, "Averages with their uncertainty",
      "Dot = mean over 210 lyrics; line = 95% bootstrap confidence interval. The agent was scored by the judge only.",
      height=430)
figures.append(("01_means_with_ci", fig,
    "A bar of the mean hides how uncertain it is. Dots with confidence intervals show the mean AND how much it "
    "could move with different lyrics (course slides: visualizing uncertainty; 'don't use bar plots for means separation').",
    "Compare models within one panel, never across panels (each metric has its own scale). If two lines overlap a lot, "
    "the difference is probably not real; this matches the statistical tests."))


# ---------------------------------------------------------------- 2. distributions (raincloud-style)
fig = make_subplots(rows=1, cols=2, subplot_titles=["Sentence-BERT similarity", "TF-IDF similarity"],
                    shared_yaxes=True, horizontal_spacing=0.06)
for col, column in enumerate(["sentence_embed", "tfidf"], start=1):
    for g in PART1:
        fig.add_trace(go.Violin(
            x=scores.loc[scores["model"] == g, column], y=[g] * (scores["model"] == g).sum(),
            orientation="h", side="positive", width=1.1, line_color=COLORS[g], fillcolor=COLORS[g], opacity=0.55,
            points="all", pointpos=-0.35, jitter=0.25, marker=dict(size=3, opacity=0.5),
            box_visible=False, meanline_visible=True, name=g, showlegend=False, spanmode="hard"), row=1, col=col)
fig.update_yaxes(categoryorder="array", categoryarray=PART1[::-1])
fig.update_xaxes(range=[0, 1], row=1, col=1)
fig.update_xaxes(rangemode="tozero", row=1, col=2)
style(fig, "How the similarity scores are spread",
      "Each dot is one lyric; the shape shows where scores are dense; the line inside marks the mean. Part 1 models only.",
      height=500)
figures.append(("02_similarity_distributions", fig,
    "A single number hides the shape of the data (course slides: Anscombe's quartet, 'above all else show the data'). "
    "A raincloud plot (from the slides) combines the density shape with every single point.",
    "TF-IDF is skewed (many lyrics near 0, a long tail): that is why we report medians. The three models' clouds "
    "overlap almost completely: scores vary much more between lyrics than between models."))


# ---------------------------------------------------------------- 3. judge scores as 100% stacked bars
fig = make_subplots(rows=1, cols=2, subplot_titles=["Meaning", "Key points"],
                    shared_yaxes=True, horizontal_spacing=0.05)
for col, measure in enumerate(["meaning", "key_points"], start=1):
    for score in [1, 2, 3, 4, 5]:
        pct = [100 * (judge.loc[judge["model"] == g, measure] == score).mean() for g in ALL]
        fig.add_trace(go.Bar(
            y=ALL, x=pct, orientation="h", name=f"score {score}", marker_color=SCORE_COLORS[score],
            text=[f"{p:.0f}%" if p >= 6 else "" for p in pct], textposition="inside", insidetextanchor="middle",
            showlegend=(col == 1), legendgroup=str(score),
            hovertemplate="%{y}: %{x:.1f}% of answers<extra>score " + str(score) + "</extra>"), row=1, col=col)
fig.update_layout(barmode="stack")
fig.update_yaxes(categoryorder="array", categoryarray=ALL[::-1])
fig.update_xaxes(range=[0, 100], ticksuffix="%")
style(fig, "How the LLM judge scored each model",
      "Share of the 210 answers that got each score (1 = wrong, 5 = fully right). Same judge, same prompt for all four.",
      height=430)
figures.append(("03_judge_scores", fig,
    "Judge scores are ordinal (1-5) and cluster on 1, 3 and 5, so a mean or a box plot hides the shape "
    "(slides: 'don't use box plots for bimodal data'). A 100% stacked bar shows the whole distribution; it is the "
    "percentage-bar alternative to a pie chart suggested in the slides.",
    "Look at the two ends: more blue (5) on the right is better, more orange (1) on the left is worse. The agent and "
    "Gemini have the most 5s; key points are low for everyone."))


# ---------------------------------------------------------------- 4. made-up rate with 95% CI
fig = go.Figure()
for g in ALL:
    flags = judge.loc[judge["model"] == g, "made_up"]
    k, n = int(flags.sum()), len(flags)
    lo, hi = proportion_confint(k, n, method="wilson")
    rate = k / n
    fig.add_trace(go.Scatter(
        x=[100 * rate], y=[g], mode="markers+text", marker=dict(size=14, color=COLORS[g]),
        text=[f"{100 * rate:.0f}%"], textposition="top center",
        error_x=dict(type="data", symmetric=False, array=[100 * (hi - rate)], arrayminus=[100 * (rate - lo)],
                     thickness=2, width=6),
        cliponaxis=False, showlegend=False, hovertemplate=f"{g}: {k} of {n} answers<br>95% CI {100*lo:.0f}–{100*hi:.0f}%<extra></extra>"))
fig.update_yaxes(categoryorder="array", categoryarray=ALL[::-1])
fig.update_xaxes(range=[0, 40], ticksuffix="%", title="answers flagged as containing a made-up fact")
style(fig, "Made-up facts, as flagged by the judge (an upper bound)",
      "Dot = share of answers flagged; line = 95% Wilson confidence interval. The judge over-flags: see the limitations.",
      height=380)
figures.append(("04_made_up_rate", fig,
    "A proportion with a confidence interval shows both the rate and how sure we are about it.",
    "The intervals overlap, which matches the tests (not significant after correction). The agent's rate is inflated: "
    "the judge does not see the song title, so naming the correct song could be flagged as invented."))


# ---------------------------------------------------------------- 5. Part 2, lyric by lyric
gem = judge[judge["model"] == "Gemini"].set_index("annotation_id")
age = judge[judge["model"] == "Agent"].set_index("annotation_id")
common = gem.index.intersection(age.index)
fig = go.Figure()
outcomes = [("agent worse", "#D55E00"), ("same", "#CFCFCF"), ("agent better", "#0072B2")]
rows = {"Meaning": "meaning", "Key points": "key_points"}
for label, color in outcomes:
    pct = []
    for measure in rows.values():
        diff = age.loc[common, measure] - gem.loc[common, measure]
        share = {"agent worse": (diff < 0).mean(), "same": (diff == 0).mean(), "agent better": (diff > 0).mean()}[label]
        pct.append(100 * share)
    fig.add_trace(go.Bar(y=list(rows), x=pct, orientation="h", name=label, marker_color=color,
                         text=[f"{p:.0f}%" for p in pct], textposition="inside", insidetextanchor="middle",
                         hovertemplate="%{y}: " + label + " on %{x:.1f}% of lyrics<extra></extra>"))
fig.update_layout(barmode="stack", legend_traceorder="normal")
fig.update_yaxes(categoryorder="array", categoryarray=["Key points", "Meaning"])
fig.update_xaxes(range=[0, 100], ticksuffix="%")
style(fig, "Did web context help? Agent vs Gemini alone, on the same lyrics",
      f"For each of the {len(common)} lyrics: did the agent get a higher, equal or lower judge score than Gemini with the lyric only?",
      height=330)
figures.append(("05_agent_vs_gemini", fig,
    "The comparison is paired (same lyrics), so the clearest view is lyric by lyric rather than two averages. "
    "A percentage bar shows the three outcomes at once.",
    "The blue part (agent better) is a bit larger than the orange part (agent worse), but most lyrics did not change: "
    "a small improvement that the tests do not confirm as significant."))


# ---------------------------------------------------------------- 6. what the agent did
rounds = answers_agent["rounds"].value_counts().sort_index()
domains = pd.Series([s["href"].split("/")[2].replace("www.", "")
                     for sources in answers_agent["sources"] for s in json.loads(sources)]).value_counts().head(12)
fig = make_subplots(rows=1, cols=2, column_widths=[0.35, 0.65], horizontal_spacing=0.18,
                    subplot_titles=["Search rounds used per lyric", "Most read websites (top 12)"])
fig.add_trace(go.Bar(x=[f"{r} round{'s' if r > 1 else ''}" for r in rounds.index], y=rounds.values,
                     marker_color=COLORS["Agent"], text=rounds.values, textposition="outside", showlegend=False,
                     hovertemplate="%{x}: %{y} lyrics<extra></extra>"), row=1, col=1)
# lollipop chart: a thin line plus a dot, lighter than full bars for many categories
fig.add_trace(go.Bar(y=domains.index[::-1], x=domains.values[::-1], orientation="h", width=0.08,
                     marker_color="#AAAAAA", showlegend=False, hoverinfo="skip"), row=1, col=2)
fig.add_trace(go.Scatter(y=domains.index[::-1], x=domains.values[::-1], mode="markers+text",
                         marker=dict(size=11, color=COLORS["Agent"]), text=domains.values[::-1],
                         textposition="middle right", showlegend=False,
                         hovertemplate="%{y}: %{x} results<extra></extra>"), row=1, col=2)
fig.update_yaxes(title="lyrics", row=1, col=1)
fig.update_xaxes(title="search results read", range=[0, domains.max() * 1.18], row=1, col=2)
style(fig, "What the agent did while searching",
      "Left: how many search rounds it used before writing (max 3). Right: which websites its search results came from.",
      height=480)
figures.append(("06_agent_behaviour", fig,
    "Bars for counts of a few categories; a lollipop chart (from the slides' bar-plot variations) for a longer ranked "
    "list, so 12 categories stay readable.",
    "Most lyrics used all 3 rounds: the agent rarely felt it had enough. Its context came mostly from YouTube, Reddit "
    "and Wikipedia; Genius never appears because it is blocked."))


# ---------------------------------------------------------------- 7. heatmap: key points by artist
table = judge.pivot_table(index="artist", columns="model", values="key_points", aggfunc="mean")[ALL]
fig = go.Figure(go.Heatmap(
    z=table.values, x=table.columns, y=table.index, colorscale="Cividis", zmin=1, zmax=5,
    text=np.round(table.values, 2), texttemplate="%{text}", textfont=dict(size=14),
    colorbar=dict(title="mean<br>key points"),
    hovertemplate="%{y}, %{x}: %{z:.2f}<extra></extra>"))
fig.update_yaxes(autorange="reversed")
style(fig, "Key points caught, by artist and model",
      "Mean judge key-points score (1-5) over the 30 lyrics of each artist. Darker = fewer key points.",
      height=470)
figures.append(("07_key_points_by_artist", fig,
    "A heatmap shows the interaction between two groupings (artist x model), as in the slides. Cividis is a sequential, "
    "perceptually uniform and colour-blind-safe colormap, right for a one-directional value (no rainbow/jet).",
    "Rows show which artists are harder to explain for every model; columns compare models within the same artist. "
    "Each cell is only 30 lyrics, so small differences are not meaningful."))


# ---------------------------------------------------------------- 8. answer length
lengths = [("Genius", eval_set["body"])]
for g, path in answer_files.items():
    lengths.append((g, pd.read_csv(path)["answer"]))
fig = go.Figure()
for g, texts in lengths:
    words = texts.astype(str).str.split().str.len()
    fig.add_trace(go.Box(x=words, name=g, orientation="h", marker_color=COLORS[g], boxpoints="outliers",
                         showlegend=False, hovertemplate=f"{g}<br>%{{x}} words<extra></extra>"))
fig.update_yaxes(categoryorder="array", categoryarray=["Genius"] + ALL)
fig.update_xaxes(title="words per explanation")
style(fig, "How long the explanations are",
      "Genius annotations vs model answers (box = middle 50%, line = median).",
      height=400)
figures.append(("08_answer_length", fig,
    "Box plots compare one numeric value across groups (slides: boxplots to compare variables). Length matters "
    "because word-overlap metrics reward longer answers.",
    "All models write longer than Genius, and their lengths are more uniform (the prompt asked for 2-4 sentences). "
    "Genius ranges from very short to very long annotations."))


# ---------------------------------------------------------------- save
for name, fig, _, _ in figures:
    fig.write_html(f"{OUT}/{name}.html", include_plotlyjs="cdn")

parts = []
for i, (name, fig, why, read) in enumerate(figures):
    parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    parts.append(f"<p class='note'><b>Why this chart:</b> {why}</p><p class='note'><b>How to read it:</b> {read}</p><hr>")
page = ("<!doctype html><html><head><meta charset='utf-8'><title>All charts</title>"
        "<style>body{font-family:Inter,Arial,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#222}"
        ".note{font-size:15px;line-height:1.55;color:#333;max-width:900px}hr{border:none;border-top:1px solid #ddd;margin:36px 0}"
        "</style></head><body><h1>All charts</h1>" + "".join(parts) + "</body></html>")
with open(f"{OUT}/all_charts.html", "w") as f:
    f.write(page)

print(f"saved {len(figures)} charts to {OUT}/ and the overview page {OUT}/all_charts.html")
