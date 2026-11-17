# %% [markdown]
# # 01 - Describing the cleaned catalogue
#
# The starting point of the project: every usable song by the seven artists.
# The same charts are drawn again later for the songs chosen for the analysis
# (one line each, because they live in src/visualization/charts.py).
#
# In VS Code each `# %%` block is a cell: click "Run Cell" above it,
# or run the whole file from the project root:
#     python notebooks/01_explore_catalogue.py
#
# Figures are written to figures/catalogue/ as .html (interactive) and .png (for the report).

# %%
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")          # so Python can find our own code in src/
from visualization import charts
from analysis import stat_tests

DATA = Path("data/processed")
songs = pd.read_csv(DATA / "songs_clean.csv")
log = pd.read_csv(DATA / "cleaning_log.csv")
LABEL = "cleaned catalogue"
print(f"{len(songs)} songs, {songs.year.min()}-{songs.year.max()}")

# %% [markdown]
# ## What the cleaning removed
# The raw Genius catalogue mixes real songs with remixes, DJ-set copies,
# interviews and unreleased leaks. Each bar is one cleaning rule.

# %%
fig = charts.cleaning_funnel(log)
charts.save(fig, "cleaning", "catalogue")
fig

# %% [markdown]
# ## Who released what, when
# One row per artist, one column per year; darker cells mean more songs.

# %%
fig = charts.releases_heatmap(songs, LABEL)
charts.save(fig, "releases", "catalogue")
fig

# %% [markdown]
# ## Annotations per song over time
# Every dot is one song (spread sideways slightly so dots don't hide each
# other). The y-axis is logarithmic: counts run from 1 to over 100, and on a
# normal axis the many songs with 5-20 annotations would be squashed together.

# %%
fig = charts.annotations_by_year(songs, LABEL)
charts.save(fig, "annotations_by_year", "catalogue")
fig

# %% [markdown]
# ## Annotations per song, by artist
# Box: the middle half of an artist's songs; line inside: the median.

# %%
fig = charts.annotations_by_artist(songs, LABEL)
charts.save(fig, "annotations_by_artist", "catalogue")
fig


# %% [markdown]
# ## Is it a bell curve? (normality check)
# Many statistical tests (t-test, ANOVA) assume normal - bell-shaped - data.
# The Shapiro-Wilk test checks that assumption; the histogram shows it.
# Annotation counts have a long tail to the right (a few very heavily
# annotated songs), so the mean sits above the median and the data is not
# normal. That is why the project uses medians and non-parametric tests
# (Kruskal-Wallis, Kolmogorov-Smirnov, Wilcoxon), which compare ranks or whole
# distributions instead of means.

# %%
check = stat_tests.normality_check(songs.annotation_count)
for name, value in check.items():
    shown = f"{value:.2e}" if name == "shapiro_p" else (
        f"{value:.2f}" if isinstance(value, float) else value)
    print(f"{name:18s} {shown}")

fig = charts.annotation_histogram(songs, LABEL, check)
charts.save(fig, "normality", "catalogue")
fig
