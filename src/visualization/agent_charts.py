"""
Part 2 charts: the agent compared with Gemini alone (the same model, without web search).
Only these two systems, on the same 210 lyrics.

Run from the project folder:
    python src/visualization/agent_charts.py

Saves each chart to figures/agent/<name>.html, plus one page with all of them:
figures/agent/agent_charts.html (opened in the browser at the end).
It also prints the numbers behind each chart.
"""
import json
import os
import webbrowser

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.stats.proportion import proportion_confint

OUT = "figures/agent"
SYSTEMS = ["Gemini", "Agent"]
COLORS = {"Gemini": "#0072B2", "Agent": "#CC79A7"}  # same colours as final_charts.py
# judge scores 1-5: orange = bad, grey = middle, blue = good (colour-blind safe)
SCORE_COLORS = {1: "#D55E00", 2: "#F2B58C", 3: "#CFCFCF", 4: "#9CC8E6", 5: "#0072B2"}
MEASURES = {"Meaning": "meaning", "Key points": "key_points"}

os.makedirs(OUT, exist_ok=True)


def style(fig, title, subtitle, height=420):
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:#666'>{subtitle}</span>",
                   x=0.01, xanchor="left"),
        font=dict(family="Arial, Helvetica, sans-serif", size=14, color="#222"),
        height=height, margin=dict(l=110, r=30, t=100, b=80),
        legend=dict(orientation="h", y=-0.22, x=0, entrywidth=130, entrywidthmode="pixels",
                    traceorder="normal", font=dict(size=13)),
    )
    return fig


# ---------------------------------------------------------------- data
judge = pd.concat([pd.read_csv("data/raw/judge_scores.csv"),
                   pd.read_csv("data/raw/judge_scores_agent.csv")])
judge["model"] = judge["model"].map({"gemini": "Gemini", "agent": "Agent"})
judge = judge[judge["model"].isin(SYSTEMS)]
judge["made_up"] = judge["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])
for col in MEASURES.values():
    judge[col] = pd.to_numeric(judge[col], errors="coerce")
    bad = judge[~judge[col].isin([1, 2, 3, 4, 5])]
    if len(bad):
        print(f"note: {len(bad)} answers have no valid 1-5 '{col}' score "
              f"(values: {bad[col].astype(str).value_counts().to_dict()}); they are left out of the charts")

gem = judge[judge["model"] == "Gemini"].set_index("annotation_id")
age = judge[judge["model"] == "Agent"].set_index("annotation_id")
common = gem.index.intersection(age.index)  # lyrics answered by both
gem, age = gem.loc[common], age.loc[common]
judge = judge[judge["annotation_id"].isin(common)]
print(f"{len(common)} lyrics answered by both Gemini and the agent\n")

answers_agent = pd.read_csv("data/raw/answers_agent.csv")
figures = []  # (file name, figure, why this chart, how to read it)


# ---------------------------------------------------------------- 1. lyric by lyric
fig = go.Figure()
outcomes = [("agent worse", "#D55E00"), ("same", "#CFCFCF"), ("agent better", "#0072B2")]
print("1. Agent vs Gemini, lyric by lyric")
counts = {}
for name, col in MEASURES.items():
    diff = (age[col] - gem[col]).dropna()
    counts[name] = {"agent worse": int((diff < 0).sum()), "same": int((diff == 0).sum()),
                    "agent better": int((diff > 0).sum())}
    print(f"   {name}: better {counts[name]['agent better']}, same {counts[name]['same']}, "
          f"worse {counts[name]['agent worse']}")
for label, color in outcomes:
    pct = [100 * counts[name][label] / sum(counts[name].values()) for name in MEASURES]
    fig.add_trace(go.Bar(y=list(MEASURES), x=pct, orientation="h", name=label, marker_color=color,
                         text=[f"{p:.0f}%" for p in pct], textposition="inside", insidetextanchor="middle",
                         customdata=[counts[name][label] for name in MEASURES],
                         hovertemplate="%{y}: " + label + " on %{customdata} lyrics (%{x:.1f}%)<extra></extra>"))
fig.update_layout(barmode="stack")
fig.update_yaxes(categoryorder="array", categoryarray=["Key points", "Meaning"])
fig.update_xaxes(range=[0, 100], ticksuffix="%")
style(fig, "Did web search help? The agent vs Gemini alone, on the same lyrics",
      f"For each of the {len(common)} lyrics: did the agent get a higher, equal or lower judge score than Gemini "
      "with the lyric only?", height=330)
figures.append(("01_agent_vs_gemini", fig,
    "The comparison is paired (the same lyrics), so the clearest view is lyric by lyric instead of two averages.",
    "Compare the blue part (agent better) with the orange part (agent worse). If they are similar in size and the "
    "grey part is large, the agent changed little."))


# ---------------------------------------------------------------- 2. score distributions
fig = make_subplots(rows=1, cols=2, subplot_titles=list(MEASURES), shared_yaxes=True, horizontal_spacing=0.05)
print("\n2. Share of answers with each judge score")
for c, (name, col) in enumerate(MEASURES.items(), start=1):
    for score in [1, 2, 3, 4, 5]:
        pct = [100 * (judge.loc[judge["model"] == s, col].dropna() == score).mean() for s in SYSTEMS]
        fig.add_trace(go.Bar(
            y=SYSTEMS, x=pct, orientation="h", name=f"score {score}", marker_color=SCORE_COLORS[score],
            text=[f"{p:.0f}%" if p >= 6 else "" for p in pct], textposition="inside", insidetextanchor="middle",
            showlegend=(c == 1), legendgroup=str(score),
            hovertemplate="%{y}: %{x:.1f}% of answers<extra>score " + str(score) + "</extra>"), row=1, col=c)
    for s in SYSTEMS:
        shares = judge.loc[judge["model"] == s, col].dropna().value_counts(normalize=True).sort_index()
        print(f"   {name}, {s}: " + ", ".join(f"{k}: {100 * v:.0f}%" for k, v in shares.items())
              + f"  (mean {judge.loc[judge['model'] == s, col].mean():.2f})")
fig.update_layout(barmode="stack")
fig.update_yaxes(categoryorder="array", categoryarray=SYSTEMS[::-1])
fig.update_xaxes(range=[0, 100], ticksuffix="%")
style(fig, "How the judge scored Gemini alone and the agent",
      "Share of answers with each score (1 = wrong, 5 = fully right). Same judge, same prompt.", height=360)
figures.append(("02_judge_scores", fig,
    "Judge scores are ordinal and cluster on 1, 3 and 5, so a 100% stacked bar shows the whole distribution "
    "(a mean or a box plot would hide it).",
    "More blue on the right = more top scores; more orange on the left = more wrong answers. "
    "Compare the two rows to see where the agent's small gain comes from."))


# ---------------------------------------------------------------- 3. made-up rate
fig = go.Figure()
print("\n3. Answers flagged as made up")
for s in SYSTEMS:
    flags = judge.loc[judge["model"] == s, "made_up"]
    k, n = int(flags.sum()), len(flags)
    lo, hi = proportion_confint(k, n, method="wilson")
    print(f"   {s}: {k} of {n} ({100 * k / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)")
    fig.add_trace(go.Scatter(
        x=[100 * k / n], y=[s], mode="markers+text", marker=dict(size=14, color=COLORS[s]),
        text=[f"{100 * k / n:.0f}%"], textposition="top center", cliponaxis=False, showlegend=False,
        error_x=dict(type="data", symmetric=False, array=[100 * (hi - k / n)], arrayminus=[100 * (k / n - lo)],
                     thickness=2, width=6),
        hovertemplate=f"{s}: {k} of {n} answers<br>95% CI {100 * lo:.0f}–{100 * hi:.0f}%<extra></extra>"))
fig.update_yaxes(categoryorder="array", categoryarray=SYSTEMS[::-1])
fig.update_xaxes(range=[0, 40], ticksuffix="%", title="answers flagged as containing a made-up fact")
style(fig, "Made-up facts, as flagged by the judge",
      "Dot = share of answers flagged; line = 95% Wilson confidence interval.", height=320)
figures.append(("03_made_up_rate", fig,
    "A rate with its confidence interval shows both the value and how sure we are about it.",
    "The agent's rate is inflated: the judge does not see the song title or artist, so real facts the agent found "
    "on the web (for example the album) can be flagged as invented."))


# ---------------------------------------------------------------- 4. what the agent did
rounds = answers_agent["rounds"].value_counts().sort_index()
domains = pd.Series([s["href"].split("/")[2].replace("www.", "")
                     for sources in answers_agent["sources"] for s in json.loads(sources)]).value_counts().head(12)
print("\n4. Search rounds per lyric: " + ", ".join(f"{r} rounds: {c}" for r, c in rounds.items()))
print("   Top websites: " + ", ".join(f"{d} ({c})" for d, c in domains.head(6).items()))
fig = make_subplots(rows=1, cols=2, column_widths=[0.35, 0.65], horizontal_spacing=0.18,
                    subplot_titles=["Search rounds used per lyric", "Most read websites (top 12)"])
fig.add_trace(go.Bar(x=[f"{r} round{'s' if r > 1 else ''}" for r in rounds.index], y=rounds.values,
                     marker_color=COLORS["Agent"], text=rounds.values, textposition="outside", showlegend=False,
                     hovertemplate="%{x}: %{y} lyrics<extra></extra>"), row=1, col=1)
fig.add_trace(go.Bar(y=domains.index[::-1], x=domains.values[::-1], orientation="h", width=0.08,
                     marker_color="#AAAAAA", showlegend=False, hoverinfo="skip"), row=1, col=2)
fig.add_trace(go.Scatter(y=domains.index[::-1], x=domains.values[::-1], mode="markers+text",
                         marker=dict(size=11, color=COLORS["Agent"]), text=domains.values[::-1],
                         textposition="middle right", showlegend=False,
                         hovertemplate="%{y}: %{x} results<extra></extra>"), row=1, col=2)
fig.update_yaxes(title="lyrics", row=1, col=1)
fig.update_xaxes(title="search results read", range=[0, domains.max() * 1.18], row=1, col=2)
style(fig, "What the agent did while searching",
      "Left: search rounds used before writing (max 3). Right: websites its search results came from.", height=480)
figures.append(("04_agent_behaviour", fig,
    "Bars for a few counts; a lollipop chart for a longer ranked list, so 12 websites stay readable.",
    "Left: how often the agent felt it had enough after 1 or 2 rounds. Right: where its context came from; "
    "Genius never appears because it is blocked."))


# ---------------------------------------------------------------- save
parts = []
for i, (name, fig, why, read) in enumerate(figures):
    fig.write_html(f"{OUT}/{name}.html", include_plotlyjs="cdn")
    fig.write_json(f"{OUT}/{name}.json")  # for the app (drawn natively by Streamlit)
    parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    parts.append(f"<p class='note'><b>Why this chart:</b> {why}</p>"
                 f"<p class='note'><b>How to read it:</b> {read}</p><hr>")
page = ("<!doctype html><html><head><meta charset='utf-8'><title>Agent vs Gemini</title>"
        "<style>body{font-family:Inter,Arial,sans-serif;max-width:1200px;margin:40px auto;padding:0 24px;color:#222}"
        ".note{font-size:15px;line-height:1.55;color:#333;max-width:900px}"
        "hr{border:none;border-top:1px solid #ddd;margin:36px 0}</style></head>"
        "<body><h1>Part 2: the agent vs Gemini alone</h1>" + "".join(parts) + "</body></html>")
page_path = f"{OUT}/agent_charts.html"
with open(page_path, "w") as f:
    f.write(page)

print(f"\nSaved {len(figures)} charts to {OUT}/ and the page {page_path}")
webbrowser.open("file://" + os.path.abspath(page_path))
