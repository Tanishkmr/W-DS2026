import plotly.graph_objects as go

from visualization.charts import INK, INK_2, MARK, SURFACE, house_style

PENDING = "#c3c2b7"    
PERIODS = [(1996, 2004), (2005, 2009), (2010, 2014), (2015, 2019),
           (2020, 2024), (2025, 2026)]


def reviewed(ann):
    return ann.state.isin(["accepted", "verified"])


def period_label(year):
    for start, end in PERIODS:
        if start <= year <= end:
            return f"{start}–{end}"
    return "other"

def status_by_period(ann):
    df = ann.assign(period=ann.year.map(period_label), ok=reviewed(ann))
    order = [f"{s}–{e}" for s, e in PERIODS]
    t = (df.groupby("period").ok.agg(n="size", reviewed="sum")
           .reindex(order).dropna())
    t["pending"] = t.n - t.reviewed
    t["pct_rev"] = 100 * t.reviewed / t.n
    t["pct_pen"] = 100 - t.pct_rev
    t.index = [f"{p}  ({int(n):,})" for p, n in zip(t.index, t.n)]

    fig = go.Figure()
    fig.add_bar(y=t.index, x=t.pct_rev, orientation="h", name="Reviewed",
                marker=dict(color=MARK, line=dict(color="white", width=2)),
                text=[f"{p:.0f}%" for p in t.pct_rev], textposition="inside",
                insidetextanchor="start", textfont=dict(color="white"),
                customdata=t.reviewed,
                hovertemplate="%{y}<br>reviewed: %{customdata:,} (%{x:.0f}%)<extra></extra>")
    fig.add_bar(y=t.index, x=t.pct_pen, orientation="h", name="Pending",
                marker=dict(color=PENDING, line=dict(color="white", width=2)),
                text=[f"{p:.0f}%" for p in t.pct_pen], textposition="inside",
                insidetextanchor="end", textfont=dict(color=INK),
                customdata=t.pending,
                hovertemplate="%{y}<br>pending: %{customdata:,} (%{x:.0f}%)<extra></extra>")
    recent = t.pct_pen.iloc[-1]
    house_style(fig, f"Since 2020 most annotations are unreviewed: {recent:.0f}% for 2025–26 songs",
                "Share of annotations accepted by a Genius editor or verified by the artist "
                "(teal) and still pending (grey), by release period of the song; "
                "number of annotations in brackets", height=440)
    fig.update_layout(barmode="stack", bargap=0.3, showlegend=True,
                      legend=dict(orientation="h", y=-0.15, x=0, traceorder="normal"),
                      margin=dict(l=190))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title=None, showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    return fig

def annotations_by_year(ann):
    years = range(int(ann.year.min()), int(ann.year.max()) + 1)
    df = ann.assign(pending=~reviewed(ann))
    t = (df.groupby("year").pending.agg(total="size", pending="sum")
           .reindex(years, fill_value=0))
    t["reviewed"] = t.total - t.pending
    t["share"] = (100 * t.pending / t.total.where(t.total > 0)).fillna(0)

    fig = go.Figure()
    fig.add_bar(x=t.index, y=t.reviewed, name="Reviewed",
                marker=dict(color=MARK, line=dict(color=SURFACE, width=1)),
                customdata=t[["total"]],
                hovertemplate="%{x}<br>reviewed: %{y:,} of %{customdata[0]:,}<extra></extra>")
    fig.add_bar(x=t.index, y=t.pending, name="Pending",
                marker=dict(color=PENDING, cornerradius=4, line=dict(color=SURFACE, width=1)),
                customdata=t[["total", "share"]],
                hovertemplate="%{x}<br>pending: %{y:,} of %{customdata[0]:,} "
                              "(%{customdata[1]:.0f}%)<extra></extra>")
    for year, row in t[t.total > 0].iterrows():
        fig.add_annotation(x=year, y=row.total, yshift=10, showarrow=False,
                           text=f"{int(row.total)}", font=dict(color=INK_2, size=10))
    recent = t.loc[t.index >= 2025]
    house_style(fig, f"{int(t.total.sum()):,} annotations: {int(t.reviewed.sum()):,} reviewed, "
                     f"{int(t.pending.sum()):,} pending",
                "Genius annotations on the study songs by release year of the song: "
                "reviewed by an editor or the artist (teal) and still pending (grey); "
                "total on top of each bar. 2025–26: "
                f"{int(recent.total.sum())} annotations, {int(recent.pending.sum())} pending",
                width=1000)
    fig.update_layout(barmode="stack", bargap=0.2, showlegend=True,
                      legend=dict(orientation="h", y=-0.18, x=0))
    fig.update_xaxes(title="Release year", dtick=2)
    fig.update_yaxes(title="Annotations")
    return fig
