"""
Statistical tests used across the project.

Kept separate from the charts: this file computes, src/visualization/charts.py
draws. (Not called statistics.py on purpose - that name belongs to a module
built into Python, and ours would hide it.)
"""

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05      # significance level used throughout the project


def normality_check(values):
    """Is this data a bell curve (normal / Gaussian)?

    Shapiro-Wilk is the standard test of normality. Its null hypothesis is
    "the data comes from a normal distribution"; a p-value below ALPHA rejects
    it. The other numbers describe the shape in plain terms:

    mean vs median     equal for a bell curve; a long right tail pulls the
                       mean above the median
    skewness           0 for a symmetric bell curve, positive for a long
                       tail to the right
    share_below_mean   0.5 for a bell curve
    """
    values = pd.Series(values).dropna()
    p_value = stats.shapiro(values).pvalue
    return {
        "n": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "skewness": stats.skew(values),
        "share_below_mean": (values < values.mean()).mean(),
        "shapiro_p": p_value,
        "is_normal": p_value >= ALPHA,
    }


def ks_compare(a, b):
    """Kolmogorov-Smirnov test: do two groups have the same distribution?

    It compares the two cumulative distributions (for each value x: the share
    of each group at or below x) and takes the largest vertical gap between
    them, D. D = 0 means identical; D = 1 means completely separate.
    p-value below ALPHA: the groups very likely come from different
    distributions. The two groups must be independent (different songs).

    Also returns where the largest gap is, so a chart can mark it.
    """
    a = np.sort(pd.Series(a).dropna().to_numpy())
    b = np.sort(pd.Series(b).dropna().to_numpy())
    result = stats.ks_2samp(a, b)

    values = np.union1d(a, b)
    share_a = np.searchsorted(a, values, side="right") / len(a)
    share_b = np.searchsorted(b, values, side="right") / len(b)
    gap = np.abs(share_a - share_b)
    at = gap.argmax()
    return {
        "n_a": len(a),
        "n_b": len(b),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "D": result.statistic,
        "ks_p": result.pvalue,
        "same_distribution": result.pvalue >= ALPHA,
        "gap_at_value": values[at],
        "share_a_at_gap": share_a[at],
        "share_b_at_gap": share_b[at],
    }


def kruskal_by_group(values, groups):
    """Kruskal-Wallis test: do several groups differ (e.g. artists)?

    Works on ranks instead of raw values, so it does not need normal data.
    p-value below ALPHA: at least one group differs from the others.

    Effect size epsilon-squared: roughly the share of the variation explained
    by the group. Common reading: about 0.01 small, 0.06 medium, 0.14 large.
    """
    data = pd.DataFrame({"value": values, "group": groups}).dropna()
    samples = [g.value.to_numpy() for _, g in data.groupby("group")]
    h, p = stats.kruskal(*samples)
    k, n = len(samples), len(data)
    epsilon_sq = (h - k + 1) / (n - k)
    size = ("negligible" if epsilon_sq < 0.01 else "small" if epsilon_sq < 0.06
            else "medium" if epsilon_sq < 0.14 else "large")
    return {"n": n, "groups": k, "H": h, "kw_p": p, "differ": p < ALPHA,
            "epsilon_sq": epsilon_sq, "effect": size}


def mann_whitney(a, b):
    """Mann-Whitney U test: does one group tend to have larger values than another?

    For two separate (independent) groups. Works on ranks, so it does not need
    normal data. p-value below ALPHA: the groups differ.

    prob_a_greater: the chance that a random value from group a is larger than
    a random value from group b (ties count half) - 0.5 means no difference.
    """
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_a": len(a), "n_b": len(b),
        "median_a": float(a.median()), "median_b": float(b.median()),
        "U": result.statistic, "mw_p": result.pvalue, "differ": result.pvalue < ALPHA,
        "prob_a_greater": result.statistic / (len(a) * len(b)),
    }


def mean_ranks_by_group(values, groups):
    """The ranks behind Kruskal-Wallis, one row per group.

    All values are put in one line from smallest to largest and numbered
    (rank 1 = smallest; ties share the average rank). If the groups did not
    matter, every group's average rank would be close to the overall average.

    ci_low / ci_high: an approximate 95% interval for each group's average
    rank (average +/- 1.96 standard errors). A guide to which groups stand
    apart, not a formal pairwise test (that would be Dunn's test).
    """
    data = pd.DataFrame({"value": values, "group": groups}).dropna()
    data["rank"] = data["value"].rank()
    table = data.groupby("group").agg(
        songs=("rank", "size"),
        median_value=("value", "median"),
        mean_rank=("rank", "mean"),
        rank_sd=("rank", "std"),
    )
    half_width = 1.96 * table.rank_sd / np.sqrt(table.songs)
    table["ci_low"] = table.mean_rank - half_width
    table["ci_high"] = table.mean_rank + half_width
    overall = data["rank"].mean()
    table["stands_apart"] = (table.ci_high < overall) | (table.ci_low > overall)
    table.attrs["overall_mean_rank"] = overall
    return table.drop(columns="rank_sd").sort_values("mean_rank")
