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

import textwrap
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
    """Apply the project look to any plotly figure.

    Long subtitles are wrapped onto several lines, and the top margin grows
    to make room for them.
    """
    sub_lines = textwrap.wrap(subtitle, width=int(width / 7.2))
    subtitle_html = "<br>".join(
        f"<span style='font-size:13px;color:{INK_2}'>{line}</span>" for line in sub_lines)
    fig.update_layout(
        title=dict(
            text=f"{title}<br>{subtitle_html}",
            x=0, xanchor="left",
            font=dict(size=18, color=INK),
        ),
        font=dict(family=FONT, size=13, color=INK_2),
        plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
        height=height, width=width,
        margin=dict(l=70, r=30, t=75 + 20 * len(sub_lines), b=60),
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

    # Median per year, with a gap (NaN) for years with too few songs. Plotly does
    # not join points across a gap, so the line never bridges years that were
    # not measured (the slides: "avoid interpolation").
    all_years = range(songs.year.min(), songs.year.max() + 1)
    per_year = (songs.groupby("year").annotation_count.agg(["median", "size"])
                     .reindex(all_years))
    per_year.loc[per_year["size"].fillna(0) < min_songs_for_median, "median"] = np.nan
    per_year = per_year.reset_index().rename(columns={"index": "year"})

    fig = go.Figure(go.Scatter(
        x=songs.year + jitter, y=songs.annotation_count, mode="markers",
        marker=dict(size=6, color=MARK, opacity=0.35, line=dict(width=0)),
        customdata=songs[["title", "artist", "year"]],
        hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}, %{customdata[2]}"
                      "<br>%{y} annotations<extra></extra>",
    ))
    subtitle = (f"Community annotations per song on Genius, {label}: "
                f"{len(songs):,} songs by {songs.artist.nunique()} artists.")
    if per_year["median"].notna().any():
        fig.add_trace(go.Scatter(
            x=per_year.year, y=per_year["median"], mode="lines+markers",
            connectgaps=False,
            line=dict(color=MARK_DARK, width=2.5),
            marker=dict(size=8, color=MARK_DARK, line=dict(color=SURFACE, width=2)),
            customdata=per_year["size"],
            hovertemplate="<b>%{x}</b><br>median %{y} annotations"
                          "<br>%{customdata} songs<extra></extra>",
        ))
        last = per_year.dropna(subset=["median"]).iloc[-1]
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


def annotations_by_artist(songs, label, test=None):
    """Distribution of annotations per song for each artist (box + every song).

    test: optional result of analysis.stat_tests.kruskal_by_group(...) for the
    same songs; if given, the title and subtitle report it.
    """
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
    title = (f"The typical song gets {medians[lo]:g} annotations for {lo} "
             f"and {medians[hi]:g} for {hi}")
    subtitle = (f"Community annotations per song ({label}); number of songs in brackets. "
                "Box: middle 50% of songs, line: median.")
    if test is not None:
        p = test["kw_p"]
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        title = (f"Artists differ, but the effect is {test['effect']}" if test["differ"]
                 else "No evidence that artists differ")
        subtitle = (f"Kruskal-Wallis test across {test['groups']} artists: H = {test['H']:.1f}, "
                    f"{p_text}. Effect size ε² = {test['epsilon_sq']:.3f}: artist explains "
                    f"about {test['epsilon_sq']:.1%} of the variation. Median annotations "
                    f"per song: {medians[lo]:g} ({lo}) to {medians[hi]:g} ({hi}).")
    house_style(fig, title, subtitle, height=480)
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



def annotation_histogram(songs, label, check, bin_width=2):
    """Histogram of annotations per song, against the bell curve it would be
    if it were normal, with the median and mean marked.

    check: the result of analysis.stat_tests.normality_check(...) for the same
    songs; this function only draws it.
    The x-axis is linear on purpose: a log scale would hide the long right tail.
    """
    x = songs.annotation_count
    p = check["shapiro_p"]
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    fig = go.Figure(go.Histogram(
        x=x, xbins=dict(start=0, end=x.max() + bin_width, size=bin_width),
        marker=dict(color=MARK, line=dict(color=SURFACE, width=1)),
        hovertemplate="%{x} annotations<br>%{y} songs<extra></extra>",
    ))

    # the bell curve a normal distribution with the same mean and spread would
    # give (normal density formula), scaled to "songs per bar" to sit on the bars
    grid = np.linspace(0, x.max(), 400)
    mean, std = check["mean"], check["std"]
    density = np.exp(-((grid - mean) ** 2) / (2 * std ** 2)) / (std * np.sqrt(2 * np.pi))
    bell = density * len(x) * bin_width
    fig.add_trace(go.Scatter(
        x=grid, y=bell, mode="lines", line=dict(color=INK_2, width=2, dash="dash"),
        hoverinfo="skip",
    ))
    # label in the empty area to the right, with an arrow to the curve's tail
    at = mean + 1.8 * std
    fig.add_annotation(x=at, y=float(np.interp(at, grid, bell)),
                       ax=60, ay=-70, showarrow=True, arrowhead=0,
                       arrowcolor=INK_2, arrowwidth=1, xanchor="left",
                       text="bell curve with the same<br>mean and spread",
                       align="left", font=dict(size=12, color=INK_2))

    for value, name, dash in [(check["median"], "median", "solid"),
                              (check["mean"], "mean", "dot")]:
        fig.add_vline(x=value, line=dict(color=MARK_DARK, width=2, dash=dash))
        fig.add_annotation(x=value, y=1, yref="y domain", yanchor="bottom",
                           xanchor="right" if name == "median" else "left",
                           xshift=-4 if name == "median" else 4, showarrow=False,
                           text=f"{name} {value:g}" if name == "median" else f"{name} {value:.1f}",
                           font=dict(size=12, color=MARK_DARK))

    house_style(fig,
                "Annotations per song are not a bell curve"
                if not check["is_normal"] else "Annotations per song look like a bell curve",
                f"{label}: {check['n']:,} songs. Shapiro-Wilk normality test: {p_text}. "
                f"Skewness {check['skewness']:.2f} (0 for a bell curve); "
                f"{check['share_below_mean']:.0%} of songs are below the mean.",
                height=500)
    fig.update_xaxes(title=f"Annotations per song (bars of {bin_width})",
                     range=[0, x.max() + bin_width])
    fig.update_yaxes(title="Songs", rangemode="tozero")
    fig.update_layout(margin=dict(t=fig.layout.margin.t + 30))   # room for the labels above the plot
    return fig


SAMPLE_COLOR = MARK          # the random sample
REST_COLOR = "#294D61"       # the songs not chosen (passes the colour-blind check against MARK)


def ks_ecdf(a, b, label_a, label_b, result):
    """Cumulative distributions of two groups, with the Kolmogorov-Smirnov gap.

    For every number of annotations x (left to right), each curve gives the
    share of that group's songs with x annotations or fewer. Similar groups
    give curves on top of each other; D is the largest vertical gap.

    result: analysis.stat_tests.ks_compare(a, b); this function only draws it.
    """
    fig = go.Figure()
    for values, name, color in [(b, label_b, REST_COLOR), (a, label_a, SAMPLE_COLOR)]:
        x = np.sort(pd.Series(values).dropna().to_numpy())
        share = np.arange(1, len(x) + 1) / len(x)
        fig.add_trace(go.Scatter(
            x=x, y=share, mode="lines", line_shape="hv", name=f"{name} ({len(x):,})",
            line=dict(color=color, width=2.5),
            hovertemplate=f"<b>{name}</b><br>%{{y:.0%}} of songs have "
                          "%{x} annotations or fewer<extra></extra>",
        ))
    # the largest vertical gap between the curves = the test statistic D
    gx, ya, yb = result["gap_at_value"], result["share_a_at_gap"], result["share_b_at_gap"]
    fig.add_shape(type="line", x0=gx, x1=gx, y0=min(ya, yb), y1=max(ya, yb),
                  line=dict(color=INK, width=5))
    # label in the empty area below the curves, with a line to the gap
    fig.add_annotation(x=np.log10(gx), y=min(ya, yb), ax=90, ay=110, showarrow=True,
                       arrowhead=0, arrowcolor=INK, arrowwidth=1, xanchor="left",
                       yanchor="top", align="left",
                       text=f"largest gap between the curves:<br>D = {result['D']:.3f} "
                            f"(at {gx:g} annotations)",
                       font=dict(size=12, color=INK))

    p = result["ks_p"]
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    title = (f"The {label_a} matches the {label_b}" if result["same_distribution"]
             else f"The {label_a} differs from the {label_b}")
    verdict = ("no evidence the two groups differ" if result["same_distribution"]
               else "the two groups differ")
    house_style(fig, title,
                f"Share of songs with at most x annotations. Kolmogorov-Smirnov test: "
                f"D = {result['D']:.3f}, {p_text} - {verdict}. "
                f"Medians {result['median_a']:g} vs {result['median_b']:g}.",
                height=500)
    fig.update_xaxes(type="log", title="Annotations per song (log scale)",
                     tickvals=[5, 10, 20, 50, 100], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Share of songs with at most x annotations",
                     tickformat=".0%", range=[0, 1.02])
    fig.update_layout(showlegend=True,
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom",
                                  font=dict(color=INK_2)))
    fig.update_layout(margin=dict(t=fig.layout.margin.t + 30))   # room for the labels above the plot
    return fig


def simulation_medians(medians, p_values, pool_median, our_median, alpha=0.05):
    """Where does our sample sit among many possible samples?

    medians, p_values: one value per repeated draw (select_songs.design_check).
    Bars: how often each sample median came up. If the method is unbiased the
    bars centre on the pool median, and about alpha of the draws fail the
    Kolmogorov-Smirnov test by chance.
    """
    medians = pd.Series(medians)
    share_failing = float(np.mean(np.asarray(p_values) < alpha))
    counts = medians.value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, width=0.4,
        marker=dict(color=MARK, cornerradius=3),
        hovertemplate="sample median %{x}<br>%{y} of the draws<extra></extra>",
    ))
    for value, name, dash, anchor, shift in [
            (pool_median, f"pool median {pool_median:g}", "dash", "left", 6),
            (our_median, f"our sample (seed 1712): {our_median:g}", "solid", "right", -6)]:
        fig.add_vline(x=value, line=dict(color=MARK_DARK if dash == "solid" else INK_2,
                                         width=2, dash=dash))
        fig.add_annotation(x=value, y=1, yref="y domain", yanchor="bottom", xanchor=anchor,
                           xshift=shift, showarrow=False, text=name,
                           font=dict(size=12, color=MARK_DARK if dash == "solid" else INK_2))
    house_style(fig,
                f"Across {len(medians):,} possible samples, the typical median is "
                f"{medians.median():g}, the same as the pool",
                f"The whole draw repeated {len(medians):,} times with different seeds. "
                f"{share_failing:.0%} of the draws fail the Kolmogorov-Smirnov test "
                f"({alpha:.0%} expected by chance), so the sampling method is unbiased.",
                height=460)
    fig.update_xaxes(title="Median annotations per song in the sample", dtick=1)
    fig.update_yaxes(title="Number of draws", rangemode="tozero")
    fig.update_layout(margin=dict(t=fig.layout.margin.t + 30))   # room for the labels above the plot
    return fig


def power_curve(lines_needed, planned=None):
    """How many annotated fragments are needed to detect a difference of a given size.

    lines_needed: a function effect size -> lines (select_songs.lines_needed).
    Effect size d (Cohen): 0.2 small, 0.5 medium, 0.8 large.
    """
    sizes = np.round(np.arange(0.1, 0.81, 0.01), 2)
    needed = [lines_needed(d) for d in sizes]
    fig = go.Figure(go.Scatter(
        x=sizes, y=needed, mode="lines", line=dict(color=MARK, width=2.5),
        hovertemplate="difference of size %{x}<br>needs %{y} fragments<extra></extra>",
    ))
    for d, word in [(0.2, "small"), (0.5, "medium"), (0.8, "large")]:
        n = lines_needed(d)
        fig.add_trace(go.Scatter(
            x=[d], y=[n], mode="markers", marker=dict(size=10, color=MARK_DARK,
            line=dict(color=SURFACE, width=2)), hoverinfo="skip"))
        last = d == 0.8
        fig.add_annotation(x=d, y=np.log10(n), xshift=-8 if last else 8, yshift=10,
                           xanchor="right" if last else "left",
                           showarrow=False, text=f"{word} ({d}): {n} fragments",
                           font=dict(size=12, color=MARK_DARK))
    if planned:
        fig.add_hline(y=planned, line=dict(color=INK_2, width=1.5, dash="dash"))
        fig.add_annotation(x=0.8, y=np.log10(planned), yshift=-10, xanchor="right",
                           yanchor="top", showarrow=False,
                           text=f"planned: at least {planned} fragments",
                           font=dict(size=12, color=INK_2))
    small = lines_needed(0.2)
    house_style(fig,
                f"To detect a small difference between two LLMs we need about {small} fragments",
                "Annotated fragments needed for 80% power at α = 0.05, paired comparison (Wilcoxon, "
                "approximate formula). Effect size: how big the difference is "
                "(0.2 small, 0.5 medium, 0.8 large).", height=460)
    fig.update_xaxes(title="Size of the difference to detect (effect size d)",
                     range=[0.08, 0.84])
    fig.update_yaxes(type="log", title="Annotated fragments needed (log scale)",
                     tickvals=[10, 20, 50, 100, 200, 500, 1000])
    return fig



def two_groups(a, b, label_a, label_b, result):
    """Annotations per song for two separate groups (box + every song), with
    the Mann-Whitney result. result: analysis.stat_tests.mann_whitney(a, b)."""
    fig = go.Figure()
    for values, name in [(b, label_b), (a, label_a)]:
        values = pd.Series(values).dropna()
        fig.add_trace(go.Box(
            x=values, name=f"{name} ({len(values)})", orientation="h",
            boxpoints="all", jitter=0.5, pointpos=0,
            marker=dict(color=MARK, opacity=0.4, size=6),
            line=dict(color=MARK_DARK, width=1.5), fillcolor="rgba(0,0,0,0)",
            hovertemplate="%{x} annotations<extra></extra>",
        ))
    p = result["mw_p"]
    p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    higher = label_a if result["median_a"] > result["median_b"] else label_b
    title = (f"The {higher} are more annotated" if result["differ"]
             else f"No evidence that the {label_a} and the {label_b} differ")
    house_style(fig, title,
                f"Mann-Whitney test: {p_text}. Medians {result['median_a']:g} ({label_a}) vs "
                f"{result['median_b']:g} ({label_b}). A song from the {label_a} has more "
                f"annotations than one from the {label_b} {result['prob_a_greater']:.0%} "
                "of the time (50% = no difference).", height=380)
    fig.update_xaxes(type="log", title="Annotations per song (log scale)",
                     tickvals=[5, 10, 20, 50, 100], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    fig.update_layout(margin=dict(l=190))
    return fig


def mean_rank_dots(table, label):
    """Average rank per group with ~95% intervals and the 'no difference' line.

    table: analysis.stat_tests.mean_ranks_by_group(...); this function only draws it.
    """
    overall = table.attrs["overall_mean_rank"]
    names = [f"{g} ({n})" for g, n in zip(table.index, table.songs)]
    fig = go.Figure(go.Scatter(
        x=table.mean_rank, y=names, mode="markers",
        marker=dict(size=11, color=MARK, line=dict(color=SURFACE, width=2)),
        error_x=dict(type="data", symmetric=False,
                     array=table.ci_high - table.mean_rank,
                     arrayminus=table.mean_rank - table.ci_low,
                     color=MARK_DARK, thickness=1.5, width=6),
        customdata=table[["median_value", "ci_low", "ci_high"]],
        hovertemplate="<b>%{y}</b><br>average rank %{x:.0f} "
                      "(95% interval %{customdata[1]:.0f}-%{customdata[2]:.0f})"
                      "<br>median %{customdata[0]:g} annotations<extra></extra>",
    ))
    fig.add_vline(x=overall, line=dict(color=INK_2, width=1.5, dash="dash"))
    fig.add_annotation(x=overall, y=1, yref="y domain", yanchor="bottom", xanchor="left",
                       xshift=6, showarrow=False,
                       text=f"if artists didn't matter: {overall:.0f}",
                       font=dict(size=12, color=INK_2))
    apart = list(table.index[table.stands_apart])
    if not apart:
        title = "Every artist sits near the middle of the ranking"
    elif len(apart) == 1:
        title = f"{apart[0]} stands apart from the middle of the ranking"
    else:
        title = f"{', '.join(apart[:-1])} and {apart[-1]} stand apart from the middle of the ranking"
    house_style(fig, title,
                f"All {int(table.songs.sum()):,} songs ({label}) ranked from fewest (1) to most "
                "annotations; dot: an artist's average rank, bar: approximate 95% interval "
                "(a guide, not a formal pairwise test). Number of songs in brackets.",
                height=460)
    fig.update_xaxes(title="Average rank of the artist's songs (higher = more annotated)",
                     showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False, ticksuffix="  ")
    fig.update_layout(margin=dict(l=190))
    fig.update_layout(margin=dict(t=fig.layout.margin.t + 30))   # room for the line's label
    return fig
