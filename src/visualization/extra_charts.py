import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, "src")          # so Python finds our own code in src/
from visualization.charts import INK_2, MARK, SEQUENTIAL, house_style, save

RECENT_FROM = 2020   # chosen because pending annotations jump from 2020 (1_status_by_period)
SEED = 1712          # same seed as final_charts.py, for the bootstrap intervals
SHOW_REFERENCE = True   # grey tick = the model's average over all 210 annotations; False to hide it
rng = np.random.default_rng(SEED)

NAMES = {"gemini": "Gemini", "qwen": "Qwen", "gptoss": "gpt-oss"}
PART1 = ["Gemini", "Qwen", "gpt-oss"]

# colours of the existing distribution_* box plots (Plotly default look)
BOX_COLORS = {"Gemini": "#3E78CF", "Qwen": "#D4804A", "gpt-oss": "#4F9D6F"}
# Okabe-Ito colours of the final charts (colour-blind safe)
COLORS = {"Gemini": "#0072B2", "Qwen": "#E69F00", "gpt-oss": "#009E73"}


# ---------------------------------------------------------------- data
eval_set = pd.read_csv("data/raw/eval_set.csv")
eval_set["recent"] = eval_set["year"] >= RECENT_FROM
period = eval_set.set_index("annotation_id")["recent"]

lexical = pd.read_csv("data/processed/scores_lexical.csv")
lexical["model"] = lexical["model"].map(NAMES)
semantic = pd.read_csv("data/processed/scores_semantic.csv")
semantic["model"] = semantic["model"].map(NAMES)

judge = pd.read_csv("data/raw/judge_scores.csv")
judge["model"] = judge["model"].map(NAMES)
judge["made_up"] = judge["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])

answer_files = {"Gemini": "data/raw/answers_gemini.csv", "Qwen": "data/raw/answers_qwen.csv",
                "gpt-oss": "data/raw/answers_gptoss20B.csv"}


# ---------------------------------------------------------------- helpers
def final_style(fig, title, subtitle, height=480, top=125):
    """Same look as final_charts.py: white background, title + one-line subtitle."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=f"<b>{title}</b><br><span style='font-size:13px;color:#666'>{subtitle}</span>",
                   x=0.01, xanchor="left"),
        font=dict(family="Inter, Arial, sans-serif", size=14, color="#222"),
        height=height, margin=dict(l=90, r=30, t=top, b=70),
        legend=dict(orientation="h", y=-0.18, x=0),
    )
    return fig


def mean_ci(values, n_boot=2000):
    """Mean and 95% bootstrap interval (resample the annotations 2000 times)."""
    v = np.asarray(values, dtype=float)
    boot = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


# ---------------------------------------------------------------- 1. box plots
def box_chart(column, label, y_title):
    fig = go.Figure()
    for g in PART1:
        values = lexical.loc[lexical["model"] == g, column]
        fig.add_trace(go.Box(
            y=values, name=g, marker_color=BOX_COLORS[g], boxpoints="all", jitter=0.4,
            pointpos=-1.8, marker=dict(size=5), showlegend=False))
    share_zero = (lexical[column] == 0).mean()
    fig.update_layout(
        title=f"Distribution of {label} scores (210 annotations per model)<br>"
              f"<span style='font-size:13px'>{share_zero:.0%} of all answers score exactly 0</span>",
        yaxis=dict(title=y_title, rangemode="tozero"), height=520)
    return fig


for column, label, y_title in [("rouge2", "ROUGE-2", "ROUGE-2 F1 (0 to 1)"),
                               ("rougeL", "ROUGE-L", "ROUGE-L F1 (0 to 1)"),
                               ("bleu", "BLEU", "BLEU (0 to 100)")]:
    fig = box_chart(column, label, y_title)
    fig.write_html(f"figures/distribution_{column}.html", include_plotlyjs="cdn")
    print(f"saved figures/distribution_{column}.html")


# ---------------------------------------------------------------- 2. annotations heatmap
songs = pd.read_csv("data/processed/songs_clean.csv")
artists = songs.groupby("artist").year.min().sort_values().index.tolist()
years = list(range(songs.year.min(), songs.year.max() + 1))
grid = (songs.groupby(["artist", "year"]).annotation_count.sum()
             .unstack(fill_value=0).reindex(index=artists, columns=years, fill_value=0))
n_songs = (songs.groupby(["artist", "year"]).size()
                .unstack(fill_value=0).reindex(index=artists, columns=years, fill_value=0))
peak_artist, peak_year = grid.stack().idxmax()

fig = go.Figure(go.Heatmap(
    z=grid.values, x=years, y=artists, colorscale=SEQUENTIAL, customdata=n_songs.values,
    xgap=2, ygap=2,
    colorbar=dict(title=dict(text="Annotations", side="top"), thickness=12, len=0.6,
                  outlinewidth=0, tickfont=dict(color=INK_2)),
    hovertemplate="<b>%{y}</b>, %{x}<br>%{z:,} annotations on %{customdata} songs<extra></extra>"))
house_style(fig, f"{int(grid.values.sum()):,} annotations on {len(songs):,} songs, {years[0]}–{years[-1]}",
            f"Genius annotations on the songs each artist released each year (cleaned catalogue). "
            f"Busiest: {peak_artist} in {peak_year}, {int(grid.loc[peak_artist, peak_year]):,} annotations.",
            height=430)
fig.update_xaxes(dtick=5, showline=False, ticks="")
fig.update_yaxes(showgrid=False, showline=False, autorange="reversed", ticksuffix="  ")
fig.update_layout(margin=dict(l=150))
save(fig, "annotations_heatmap", "catalogue")


# ---------------------------------------------------------------- 3. annotations per song
per_song = eval_set.groupby("song_id").size()
counts = per_song.value_counts().sort_index()
n_songs_eval = len(per_song)
shared = int(per_song[per_song > 1].sum())

fig = go.Figure(go.Bar(
    x=counts.index.astype(str), y=counts.values, marker=dict(color=MARK, cornerradius=4),
    text=counts.values, textposition="outside",
    hovertemplate="%{y} songs give %{x} annotation(s)<extra></extra>"))
house_style(fig, f"The 210 evaluation annotations come from {n_songs_eval} songs",
            f"Number of songs by how many of the 210 annotations they give. {shared} of the 210 "
            f"annotations share their song with at least one other, so they are not fully independent.",
            height=430)
fig.update_xaxes(title="Annotations from the same song")
fig.update_yaxes(title="Songs", rangemode="tozero")
save(fig, "8_annotations_per_song", "sample")
print(f"\nAnnotations per song: {n_songs_eval} songs; {counts.to_dict()} ; {shared} of 210 share a song")


# ---------------------------------------------------------------- 4. judge scores: recent songs, then older songs
# Two separate charts with the SAME axis ranges, so they can be compared side by side.
panels = [("Meaning (1-5)", "meaning"), ("Key points (1-5)", "key_points"), ("Made up (% flagged)", "made_up")]
groups = {"recent": eval_set.loc[eval_set["recent"]], "older": eval_set.loc[~eval_set["recent"]]}


def judge_stats(ids):
    """Mean (made up: % flagged) and 95% interval for each model and panel, on these annotations."""
    out = {}
    for name, column in panels:
        for g in PART1:
            everything = judge[judge["model"] == g]
            part = everything[everything["annotation_id"].isin(ids)]
            if column == "made_up":
                k, n = int(part["made_up"].sum()), len(part)
                lo, hi = proportion_confint(k, n, method="wilson")
                out[(name, g)] = (100 * k / n, 100 * lo, 100 * hi, 100 * everything["made_up"].mean())
            else:
                m, lo, hi = mean_ci(part[column])
                out[(name, g)] = (m, lo, hi, everything[column].mean())
    return out


stats = {key: judge_stats(set(df["annotation_id"])) for key, df in groups.items()}

# one shared x-range per panel, wide enough for both charts
ranges = {}
for name, _ in panels:
    lows = [stats[k][(name, g)][1] for k in stats for g in PART1]
    highs = [stats[k][(name, g)][2] for k in stats for g in PART1]
    pad = 0.05 * (max(highs) - min(lows))
    ranges[name] = [min(lows) - pad, max(highs) + pad]

for key, title_part, file in [("recent", f"songs from {RECENT_FROM} on", "recent_songs_judge"),
                              ("older", f"songs before {RECENT_FROM}", "older_songs_judge")]:
    df = groups[key]
    n, n_reviewed = len(df), int(df["reviewed"].sum())
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels],
                        shared_yaxes=True, horizontal_spacing=0.05)
    rows = []
    for col, (name, column) in enumerate(panels, start=1):
        for i, g in enumerate(PART1):
            m, lo, hi, overall = stats[key][(name, g)]
            rows.append((name, g, round(m, 2), round(lo, 2), round(hi, 2), round(overall, 2)))
            fig.add_trace(go.Scatter(
                x=[m], y=[i], mode="markers", marker=dict(size=12, color=COLORS[g]),
                error_x=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo],
                             thickness=2, width=5, color=COLORS[g]),
                showlegend=False,
                hovertemplate=f"{g}, {title_part}<br>%{{x:.2f}} (95% CI {lo:.2f}–{hi:.2f})"
                              f"<extra>{name}</extra>"), row=1, col=col)
            if SHOW_REFERENCE:
                fig.add_trace(go.Scatter(
                    x=[overall], y=[i], mode="markers", showlegend=False,
                    marker=dict(symbol="line-ns", size=18, line=dict(color="#999", width=2)),
                    hovertemplate=f"{g}, all 210 annotations: %{{x:.2f}}<extra>reference</extra>"),
                    row=1, col=col)
        fig.update_xaxes(range=ranges[name], row=1, col=col)
    if SHOW_REFERENCE:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="all 210 annotations (reference)",
                                 marker=dict(symbol="line-ns", size=18, line=dict(color="#999", width=2))))
    fig.update_yaxes(tickvals=list(range(len(PART1))), ticktext=PART1, autorange="reversed")
    final_style(fig, f"How the LLM judge scored the {n} annotations on {title_part}",
                f"Dot = mean (made up: share flagged), line = 95% interval. {n_reviewed} of these {n} "
                f"Genius annotations are reviewed, {n - n_reviewed} still pending.<br>"
                f"Same axes as the {'older' if key == 'recent' else 'recent'}-songs chart, so the two can be compared.",
                height=480, top=160)
    fig.write_html(f"figures/{file}.html", include_plotlyjs="cdn")
    print(f"\nsaved figures/{file}.html")
    print(pd.DataFrame(rows, columns=["metric", "model", key, "ci_low", "ci_high", "all_210"]).to_string(index=False))


# ---------------------------------------------------------------- 6. reviewed vs pending reference
# Are pending (unchecked) Genius annotations weaker references? If answers score lower
# against pending annotations than against reviewed ones, the reference is part of the problem.
status = eval_set.set_index("annotation_id")["reviewed"].astype(bool)
n_rev, n_pen = int(status.sum()), int((~status).sum())

fig = make_subplots(rows=1, cols=2, subplot_titles=["Judge: meaning (1-5)", "Judge: key points (1-5)"],
                    shared_yaxes=True, horizontal_spacing=0.06)
rows = []
for col, column in enumerate(["meaning", "key_points"], start=1):
    for i, g in enumerate(PART1):
        part = judge[judge["model"] == g].copy()
        part["reviewed"] = part["annotation_id"].map(status)
        for reviewed, offset, fill in [(True, -0.15, COLORS[g]), (False, 0.15, "white")]:
            m, lo, hi = mean_ci(part.loc[part["reviewed"] == reviewed, column])
            label = "reviewed" if reviewed else "pending"
            rows.append((column, g, label, round(m, 3), round(lo, 3), round(hi, 3)))
            fig.add_trace(go.Scatter(
                x=[m], y=[i + offset], mode="markers",
                marker=dict(size=11, color=fill, line=dict(color=COLORS[g], width=2)),
                error_x=dict(type="data", symmetric=False, array=[hi - m], arrayminus=[m - lo],
                             thickness=1.5, width=4, color=COLORS[g]),
                showlegend=False,
                hovertemplate=f"{g}, {label} reference<br>mean %{{x:.2f}}<br>"
                              f"95% CI {lo:.2f}–{hi:.2f}<extra></extra>"), row=1, col=col)
for label, fill in [(f"reviewed Genius annotation (n = {n_rev})", "#555"),
                    (f"pending Genius annotation (n = {n_pen})", "white")]:
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                             marker=dict(size=11, color=fill, line=dict(color="#555", width=2))))
fig.update_yaxes(tickvals=list(range(len(PART1))), ticktext=PART1, autorange="reversed")
final_style(fig, "Judge scores when the Genius reference is reviewed vs still pending (exploratory)",
            "Dot = mean, line = 95% bootstrap interval. Lower scores against pending references suggest<br>"
            "the unchecked annotations, not the models, are part of the gap.", height=500, top=160)
fig.write_html("figures/reviewed_vs_pending_judge.html", include_plotlyjs="cdn")
print("\nsaved figures/reviewed_vs_pending_judge.html")
print(pd.DataFrame(rows, columns=["metric", "model", "reference", "mean", "ci_low", "ci_high"]).to_string(index=False))


# ---------------------------------------------------------------- 5. length vs ROUGE-1
fig = go.Figure()
rhos = {}
for g, path in answer_files.items():
    answers = pd.read_csv(path)
    answers["words"] = answers["answer"].astype(str).str.split().str.len()
    data = answers.merge(lexical[lexical["model"] == g], on="annotation_id")
    rho = spearmanr(data["words"], data["rouge1"]).statistic
    rhos[g] = rho
    slope, intercept = np.polyfit(data["words"], data["rouge1"], 1)
    xs = np.array([data["words"].min(), data["words"].max()])
    fig.add_trace(go.Scatter(
        x=data["words"], y=data["rouge1"], mode="markers", name=f"{g} (ρ = {rho:.2f})",
        legendgroup=g, marker=dict(size=7, color=COLORS[g], opacity=0.45),
        hovertemplate=f"{g}<br>%{{x}} words<br>ROUGE-1 %{{y:.3f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", legendgroup=g,
                             showlegend=False, line=dict(color=COLORS[g], width=2.5),
                             hoverinfo="skip"))
avg = np.mean(list(rhos.values()))
title = ("Longer answers tend to score higher on ROUGE-1" if avg > 0.1 else
         "Longer answers tend to score lower on ROUGE-1" if avg < -0.1 else
         "Answer length barely affects ROUGE-1")
fig.update_xaxes(title="words in the answer")
fig.update_yaxes(title="ROUGE-1 F1", rangemode="tozero")
final_style(fig, title,
            "One dot per answer; line = straight-line trend per model.<br>ρ = Spearman rank correlation "
            "(0 = no relation, 1 = longer always scores higher).", height=500)
fig.write_html("figures/length_vs_rouge1.html", include_plotlyjs="cdn")
print("\nsaved figures/length_vs_rouge1.html")
print("Spearman correlation, words vs ROUGE-1:", {g: round(float(r), 2) for g, r in rhos.items()})
