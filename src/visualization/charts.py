"""
Shared chart style and the dataset-description charts.

Every chart function takes a table of songs and a short label for the subset
("cleaned catalogue", "study sample", ...), so the same figures can be drawn
for the full catalogue now and again for the songs chosen for the analysis.

Design rules followed (Web & Data Science slides, "Data visualization"):
- show the data, not only summaries: every song is a dot (Anscombe / Datasaurus)
- one consistent style across all figures ("create your brand")
- no pies, no word clouds, no rainbow colour maps
- sequential colour (one hue, light -> dark) for amounts, as in the heatmap
- colour-blind safe: identity is never carried by colour alone
- light gridlines and axes, so the data stands out
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------- palette ---
# Teal palette chosen for the project. Checked for contrast against the
# background; as a set of *group* colours its darker shades are too similar,
# so it is used here for one-series charts and the light-to-dark heatmap.
INK = "#05161A"          # titles                       (18:1 on background)
INK_2 = "#294D61"        # axis labels, notes            (8.8:1)
MARK = "#0F969C"         # data points and bars          (3.5:1)
MARK_DARK = "#072E33"    # summary lines (medians, boxes) (14:1)
GRID = "#e1e0d9"         # neutral, so gridlines stay in the background
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# light -> dark, single hue (two tints of MARK, then the palette's own steps);
# zero is the background colour so an empty cell reads as empty
SEQUENTIAL = [[0.0, SURFACE], [0.001, "#9fd5d7"], [0.2, "#57b6ba"],
              [0.45, MARK], [0.7, "#0C7075"], [0.88, MARK_DARK], [1.0, INK]]

FIG_DIR = Path("figures")


def house_style(fig, title, subtitle, height=520, width=900):
    """Apply the project look to any plotly figure."""
    fig.update_layout(
        title=dict(
            text=f"{title}<br><span style='font-size:13px;color:{INK_2}'>{subtitle}</span>",
            x=0, xanchor="left", font=dict(size=18, color=INK),
        ),
        font=dict(family=FONT, size=13, color=INK_2),
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        height=height, width=width,
        margin=dict(l=70, r=30, t=95, b=60),
        showlegend=False,
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, size=12, color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=AXIS)
    return fig


def save(fig, name, folder):
    """Write an interactive .html and a .png for the report (needs kaleido).

    folder: which stage the figure belongs to, e.g. "catalogue" or "sample";
    the files go to figures/<folder>/<name>.html and .png
    """
    out = FIG_DIR / folder
    out.mkdir(parents=True, exist_ok=True)
    fig.write_html(out / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(out / f"{name}.png", scale=2)
        print(f"saved {out}/{name}.html and .png")
    except Exception as err:          # PNG export depends on a local browser
        print(f"saved {out}/{name}.html (PNG skipped: {type(err).__name__})")


def _log_label(fig, axis_value):
    """Plotly places labels on a log axis in log10 units."""
    return np.log10(axis_value)


# ----------------------------------------------------------------- charts ---
def annotations_by_year(songs, label, min_songs_for_median=20):
    """Every song as a dot by release year, with the yearly median as a line.

    The median is only drawn for years with enough songs; a median of a
    handful of songs jumps around and means little.
    """
    rng = np.random.default_rng(42)                     # same jitter every run
    jitter = rng.uniform(-0.3, 0.3, len(songs))
    q1, q3 = songs.annotation_count.quantile([0.25, 0.75])

    per_year = songs.groupby("year").annotation_count.agg(["median", "size"]).reset_index()
    per_year = per_year[per_year["size"] >= min_songs_for_median]

    fig = go.Figure(go.Scatter(
        x=songs.year + jitter, y=songs.annotation_count, mode="markers",
        marker=dict(size=6, color=MARK, opacity=0.35, line=dict(width=0)),
        customdata=songs[["title", "artist", "year"]],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}, %{customdata[2]}"
                      "<br>%{y} annotations<extra></extra>",
    ))
    subtitle = (f"Community annotations per song on Genius, {label}: "
                f"{len(songs):,} songs by {songs.artist.nunique()} artists.")
    if len(per_year):
        fig.add_trace(go.Scatter(
            x=per_year.year, y=per_year["median"], mode="lines+markers",
            line=dict(color=MARK_DARK, width=2.5),
            marker=dict(size=8, color=MARK_DARK, line=dict(color=SURFACE, width=2)),
            customdata=per_year["size"],
            hovertemplate="<b>%{x}</b><br>median %{y} annotations"
                          "<br>%{customdata} songs<extra></extra>",
        ))
        last = per_year.iloc[-1]
        fig.add_annotation(x=last.year, y=_log_label(fig, last["median"]),
                           xshift=10, xanchor="left", showarrow=False,
                           text="median", font=dict(size=12, color=MARK_DARK))
        subtitle += f" Line: median per year (years with {min_songs_for_median}+ songs)."

    house_style(fig, f"Half of the songs have between {q1:.0f} and {q3:.0f} annotations",
                subtitle)
    fig.update_yaxes(type="log", title="Annotations per song (log scale)",
                     tickvals=[1, 3, 10, 30, 100], range=[-0.05, 2.15])
    fig.update_xaxes(title="Release year", dtick=5,
                     range=[songs.year.min() - 0.5, songs.year.max() + 1])
    fig.update_layout(margin=dict(r=80))                # room for the "median" label
    return fig


def releases_heatmap(songs, label):
    """Songs per artist per year: one row per artist, darker = more songs."""
    first_year = songs.groupby("artist").year.min().sort_values()
    artists = first_year.index.tolist()                 # earliest career on top
    years = list(range(songs.year.min(), songs.year.max() + 1))
    counts = (songs.groupby(["artist", "year"]).size()
                   .unstack(fill_value=0)
                   .reindex(index=artists, columns=years, fill_value=0))

    fig = go.Figure(go.Heatmap(
        z=counts.values, x=years, y=artists, colorscale=SEQUENTIAL,
        xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Songs", side="top"), thickness=12, len=0.6,
                      outlinewidth=0, tickfont=dict(color=INK_2)),
        hovertemplate="<b>%{y}</b>, %{x}<br>%{z} songs<extra></extra>",
    ))
    house_style(fig,
                f"{len(songs):,} songs by {len(artists)} artists, "
                f"{years[0]}–{years[-1]}",
                f"Songs released per artist per year ({label}).", height=430)
    fig.update_xaxes(dtick=5, showline=False, ticks="")
    fig.update_yaxes(showgrid=False, showline=False, autorange="reversed", ticksuffix="  ")
    fig.update_layout(margin=dict(l=150))
    return fig


def annotations_by_artist(songs, label):
    """Distribution of annotations per song for each artist (box + every song)."""
    medians = songs.groupby("artist").annotation_count.median().sort_values()
    fig = go.Figure()
    for artist in medians.index:
        a = songs[songs.artist == artist]
        fig.add_trace(go.Box(
            x=a.annotation_count, name=f"{artist} ({len(a)})", orientation="h",
            boxpoints="all", jitter=0.5, pointpos=0,
            marker=dict(color=MARK, opacity=0.3, size=5),
            line=dict(color=MARK_DARK, width=1.5), fillcolor="rgba(0,0,0,0)",
            customdata=a[["title", "year"]],
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})"
                          "<br>%{x} annotations<extra></extra>",
        ))
    lo, hi = medians.index[0], medians.index[-1]
    house_style(fig,
                f"The typical song gets {medians[lo]:.0f} annotations for {lo} "
                f"and {medians[hi]:.0f} for {hi}",
                f"Community annotations per song ({label}); number of songs in brackets. "
                "Box: middle 50% of songs, line: median.", height=480)
    fig.update_xaxes(type="log", title="Annotations per song (log scale)",
                     tickvals=[1, 3, 10, 30, 100], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    fig.update_layout(margin=dict(l=190))
    return fig


def cleaning_funnel(log):
    """How many songs each cleaning rule removed, in the order applied."""
    steps = log[log.songs_removed > 0].iloc[::-1]          # first rule on top
    raw_total, kept = log.songs_left.iloc[0], log.songs_left.iloc[-1]
    fig = go.Figure(go.Bar(
        x=steps.songs_removed, y=steps.step, orientation="h",
        marker=dict(color=MARK, cornerradius=4),
        text=steps.songs_removed.map("{:,}".format), textposition="outside",
        textfont=dict(color=INK_2), cliponaxis=False,
        hovertemplate="%{y}<br>%{x:,} songs removed<extra></extra>",
    ))
    house_style(fig, f"Cleaning kept {kept:,} of {raw_total:,} catalogue entries",
                "Songs removed by each rule, applied top to bottom", height=460)
    fig.update_layout(margin=dict(l=420), bargap=0.35)
    fig.update_xaxes(title="Songs removed", showgrid=True, gridcolor=GRID,
                     range=[0, steps.songs_removed.max() * 1.15])
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    return fig
