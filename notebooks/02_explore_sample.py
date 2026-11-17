# %% [markdown]
# # 02 - Choosing the study songs: the statistical checks
#
# The songs chosen by src/data/select_songs.py: a stratified random sample
# (source = "random") plus hand-picked songs (source = "hand-picked").
# The cells follow the order of the argument (step 1, the normality check,
# is in notebook 01 because it uses the whole catalogue):
#
#   2. Do artists differ?               Kruskal-Wallis  -> balance by artist
#   3. How many fragments are needed?   power           -> sample size
#   5. Is the random sample representative?   Kolmogorov-Smirnov
#   6. Is the sampling method fair?     1,000 repeated draws
#   7. Are the hand-picked songs different?   Mann-Whitney -> report separately
#
# Run from the project root:
#     python notebooks/02_explore_sample.py
# Figures go to figures/sample/.

# %%
import importlib.util
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "src")
from visualization import charts
from analysis import stat_tests

# Read the selection settings and functions straight from select_songs.py, so
# this notebook always uses the same pool definition (loaded by file path to
# avoid a clash with the project's own data/ folder).
spec = importlib.util.spec_from_file_location("select_songs", "src/data/select_songs.py")
select_songs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select_songs)

DATA = Path("data/processed")
songs = pd.read_csv(DATA / "songs_clean.csv")
study = pd.read_csv(DATA / "study_songs.csv")

pool = songs[songs.annotation_count >= select_songs.MIN_ANNOTATIONS]
random_sample = study[study.source == "random"]
hand_picked = study[study.source == "hand-picked"]
not_chosen = pool[~pool.song_id.isin(random_sample.song_id)]
print(f"pool {len(pool)}, random sample {len(random_sample)}, "
      f"not chosen {len(not_chosen)}, hand-picked {len(hand_picked)}")


def show(result):
    """Print a test result, one value per line."""
    for name, value in result.items():
        shown = f"{value:.3g}" if isinstance(value, float) else value
        print(f"  {name:16s} {shown}")


# %% [markdown]
# ## 2. Do artists differ? (Kruskal-Wallis)
# Tested on the pool the sample is drawn from. Artists differ significantly
# but with a small effect, so the sample is balanced: the same number of songs
# per artist.

# %%
kw = stat_tests.kruskal_by_group(pool.annotation_count, pool.artist)
show(kw)
fig = charts.annotations_by_artist(pool, "songs with 5+ annotations", test=kw)
charts.save(fig, "2_kruskal_artists", "sample")
fig

# %% [markdown]
# ### 2b. Which artists stand apart? (the ranks behind Kruskal-Wallis)
# All pool songs in one line from fewest to most annotations, numbered 1 to N.
# Each artist's average rank; if artists did not matter, all would sit near
# the overall average. The intervals are a guide, not a formal pairwise test.

# %%
ranks = stat_tests.mean_ranks_by_group(pool.annotation_count, pool.artist)
print(ranks.round(0).to_string())
print(f"overall average rank: {ranks.attrs['overall_mean_rank']:.0f}")
fig = charts.mean_rank_dots(ranks, "songs with 5+ annotations")
charts.save(fig, "2b_mean_ranks", "sample")
fig

# %% [markdown]
# ## 3. How many annotated fragments are needed? (power)
# An annotated fragment is one test item: a highlighted piece of lyrics with
# its Genius annotation. The smaller the difference between two LLMs we want
# to detect, the more fragments we need.

# %%
for d in (0.2, 0.5, 0.8):
    print(f"  effect size {d}: {select_songs.lines_needed(d)} fragments")
fig = charts.power_curve(select_songs.lines_needed, planned=select_songs.lines_needed(0.2))
charts.save(fig, "3_power", "sample")
fig

# %% [markdown]
# ## 5. Is the random sample representative? (Kolmogorov-Smirnov)
# Compares the random sample with the songs NOT chosen (two separate groups,
# as the test requires). D is the largest vertical gap between the two
# cumulative curves.

# %%
ks = stat_tests.ks_compare(random_sample.annotation_count, not_chosen.annotation_count)
show(ks)
fig = charts.ks_ecdf(random_sample.annotation_count, not_chosen.annotation_count,
                     "random sample", "songs not chosen", ks)
charts.save(fig, "5_ks_sample_vs_not_chosen", "sample")
fig

# %% [markdown]
# ## 6. Is the sampling method fair? (1,000 repeated draws)
# Steps 4 and 5 repeated 1,000 times with seeds 0-999 (our sample uses 1712,
# so it is not one of them). Takes about 10 seconds.

# %%
sim_p, sim_medians = select_songs.design_check(pool)
print(f"  typical sample median {pd.Series(sim_medians).median():g}, "
      f"pool median {pool.annotation_count.median():g}, "
      f"draws failing the test {(sim_p < stat_tests.ALPHA).mean():.0%}")
fig = charts.simulation_medians(sim_medians, sim_p,
                                pool_median=pool.annotation_count.median(),
                                our_median=random_sample.annotation_count.median())
charts.save(fig, "6_simulation_medians", "sample")
fig

# %% [markdown]
# ## 7. Are the hand-picked songs different? (Mann-Whitney)
# Hand-picked songs were not chosen at random, so they are reported separately.
# This test shows how they differ from the random sample.

# %%
if len(hand_picked):
    mw = stat_tests.mann_whitney(hand_picked.annotation_count, random_sample.annotation_count)
    show(mw)
    fig = charts.two_groups(hand_picked.annotation_count, random_sample.annotation_count,
                            "hand-picked songs", "random sample", mw)
    charts.save(fig, "7_mann_whitney_hand_picked", "sample")
    fig
else:
    print("no hand-picked songs in data/hand_picked_songs.csv")
