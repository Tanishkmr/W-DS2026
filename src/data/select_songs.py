"""
Step 3 - Choose the songs for the study (stratified random sample).

Population: cleaned songs with at least MIN_ANNOTATIONS community annotations.
Sample:     SONGS_PER_ARTIST songs per artist, drawn at random with a fixed
            seed, so the same songs are chosen every time the script runs.

Why these choices (see the EDA slides: population and sample, Kruskal-Wallis,
effect size, power, independence of observations):
- equal songs per artist: a Kruskal-Wallis test shows artists differ in how
  many annotations their songs get (significant, but a small effect), so the
  sample is balanced by artist so that no artist dominates the results
- up to RECENT_PER_ARTIST songs per artist come from RECENT_FROM onwards:
  a purely random draw would contain almost no recent songs, which would make
  it impossible to check whether LLMs do worse on songs released after their
  training data
- 210 songs x 1-2 annotated lines each gives well over ~200 lines, which a power
  calculation shows is enough to detect even a small difference between two
  LLMs; spreading lines over many songs keeps them closer to independent

After drawing, the sample is compared with the songs that were NOT chosen
(Kolmogorov-Smirnov test on annotation counts) to check it is representative,
and the whole draw is repeated 1000 times with other seeds to check that the
sampling method itself is unbiased. The seed is fixed in advance: re-drawing
until the numbers look nicer would be cherry-picking.

Hand-picked songs: songs listed in data/hand_picked_songs.csv are added AFTER
the random draw, so they never change which songs the random draw picks. They
are marked source = "hand-picked" (random songs: source = "random") so the
main results and all checks can use the random songs only, and hand-picked
songs can be reported separately (they are likely to be famous and well known
to LLMs, so mixing them in would make the LLMs look better than they are).

Run from the project root:
    python src/data/select_songs.py

Input:  data/processed/songs_clean.csv
        data/hand_picked_songs.csv          (optional: artist,title,reason)
Output: data/processed/study_songs.csv    (the chosen songs, with a source column)
        data/processed/sample_checks.csv  (test results, for the report)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path("data/processed")
HAND_PICKED_PATH = Path("data/hand_picked_songs.csv")
MIN_ANNOTATIONS = 5             # enough candidates per song; lower would let in songs with almost nothing to evaluate
SONGS_PER_ARTIST = 30
RECENT_FROM = 2025
RECENT_PER_ARTIST = 4
SEED = 1712                     # fixed in advance (presentation date, 17/12); never changed after seeing results

# For the power calculation: two-sided test at alpha = 0.05 with 80% power
ALPHA, POWER = 0.05, 0.80
WILCOXON_EFFICIENCY = 0.955     # Wilcoxon needs ~5% more pairs than a t-test


def kruskal_by_artist(pool):
    """Do artists differ in annotations per song? Returns H, p and effect size.

    Effect size epsilon-squared: roughly the share of the variation in
    annotation counts that is explained by which artist a song is by.
    """
    groups = [g.annotation_count.to_numpy() for _, g in pool.groupby("artist")]
    h, p = stats.kruskal(*groups)
    epsilon_sq = (h - len(groups) + 1) / (len(pool) - len(groups))
    return h, p, epsilon_sq


def lines_needed(effect_size):
    """How many paired lines are needed to detect a difference of this size."""
    z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)
    return int(np.ceil((z / effect_size) ** 2 / WILCOXON_EFFICIENCY))


def draw_sample(pool, rng):
    """SONGS_PER_ARTIST per artist, of which up to RECENT_PER_ARTIST are recent."""
    picked = []
    for artist, songs in pool.groupby("artist"):
        recent = songs[songs.year >= RECENT_FROM]
        older = songs[songs.year < RECENT_FROM]
        n_recent = min(RECENT_PER_ARTIST, len(recent))
        n_older = SONGS_PER_ARTIST - n_recent
        picked.append(recent.sample(n=n_recent, random_state=rng))
        picked.append(older.sample(n=n_older, random_state=rng))
    sample = pd.concat(picked)
    sample["recent"] = sample.year >= RECENT_FROM
    return sample.sort_values(["artist", "year", "title"]).reset_index(drop=True)


def _key(text):
    """Lower-case and unify apostrophes, so "Don't" and "Don’t" match."""
    return str(text).lower().replace("’", "'").replace("‘", "'").strip()


def load_hand_picked(songs):
    """Look up the songs listed in data/hand_picked_songs.csv by artist + title.

    Only songs that survived cleaning can be added. Unmatched lines are
    reported, not silently dropped.
    """
    if not HAND_PICKED_PATH.exists():
        return songs.iloc[0:0]
    wanted = pd.read_csv(HAND_PICKED_PATH).dropna(subset=["artist", "title"])
    lookup = songs.assign(_artist=songs.artist.map(_key), _title=songs.title.map(_key))

    found = []
    for row in wanted.itertuples():
        match = lookup[(lookup._artist == _key(row.artist)) & (lookup._title == _key(row.title))]
        if match.empty:
            print(f"  !! hand-picked song not found in the cleaned catalogue: "
                  f"{row.artist} - {row.title} (check the spelling against "
                  f"data/processed/songs_clean.csv)")
            continue
        song = match.iloc[0]
        if song.annotation_count < MIN_ANNOTATIONS:
            print(f"  note: {song.artist} - {song.title} has only "
                  f"{song.annotation_count} annotations")
        found.append(match.iloc[[0]].drop(columns=["_artist", "_title"]))
    return pd.concat(found) if found else songs.iloc[0:0]


def design_check(pool, n_draws=1000):
    """Is the sampling *method* unbiased, independent of our particular draw?

    Repeats the whole draw n_draws times with different seeds. If the method
    is fair, the typical sample looks like the pool, and only about 5% of draws
    "fail" the Kolmogorov-Smirnov test by chance (that is what alpha = 0.05
    means). Our real draw is one of these; the seed is fixed in advance and
    never changed after looking at results.
    """
    p_values, medians = [], []
    for seed in range(n_draws):
        draw = draw_sample(pool, np.random.RandomState(seed))
        rest = pool[~pool.song_id.isin(draw.song_id)]
        p_values.append(stats.ks_2samp(draw.annotation_count, rest.annotation_count).pvalue)
        medians.append(draw.annotation_count.median())
    return np.array(p_values), np.array(medians)     # one value per repeated draw


def main():
    songs = pd.read_csv(DATA / "songs_clean.csv")
    pool = songs[songs.annotation_count >= MIN_ANNOTATIONS]
    rng = np.random.RandomState(SEED)

    h, p_artist, eps_sq = kruskal_by_artist(pool)
    sample = draw_sample(pool, rng)
    not_chosen = pool[~pool.song_id.isin(sample.song_id)]

    # Is the sample representative? Compare it with the songs left out.
    # Two separate groups of songs, so the samples are independent.
    ks = stats.ks_2samp(sample.annotation_count, not_chosen.annotation_count)
    sim_p, sim_medians = design_check(pool)
    share_failing, typical_median = np.mean(sim_p < ALPHA), float(np.median(sim_medians))

    checks = pd.DataFrame([
        ("population: songs with >= %d annotations" % MIN_ANNOTATIONS, len(pool), ""),
        ("sample size (songs)", len(sample), ""),
        ("recent songs in sample (%d+)" % RECENT_FROM, int(sample.recent.sum()), ""),
        ("Kruskal-Wallis across artists: H", round(h, 1), "do artists differ?"),
        ("Kruskal-Wallis across artists: p-value", f"{p_artist:.2g}", ""),
        ("Kruskal-Wallis effect size (epsilon squared)", round(eps_sq, 3),
         "share of variation explained by artist"),
        ("lines needed, small effect (d=0.2)", lines_needed(0.2), "power 80%, alpha 0.05"),
        ("lines needed, medium effect (d=0.5)", lines_needed(0.5), "power 80%, alpha 0.05"),
        ("median annotations: sample", sample.annotation_count.median(), ""),
        ("median annotations: not chosen", not_chosen.annotation_count.median(), ""),
        ("Kolmogorov-Smirnov sample vs not chosen: D", round(ks.statistic, 3),
         "largest gap between the two distributions"),
        ("Kolmogorov-Smirnov sample vs not chosen: p-value", round(ks.pvalue, 3),
         "p > 0.05: no evidence the sample differs"),
        ("1000 repeated draws: median of sample medians", typical_median,
         "compare with the pool median below"),
        ("median annotations: whole pool", pool.annotation_count.median(), ""),
        ("1000 repeated draws: share with p < 0.05", f"{share_failing:.0%}",
         "about 5% expected by chance if the method is unbiased"),
    ], columns=["check", "value", "note"])

    # Hand-picked songs are added after the draw (and never twice).
    hand = load_hand_picked(songs)
    hand = hand[~hand.song_id.isin(sample.song_id)].assign(recent=lambda d: d.year >= RECENT_FROM)
    study = pd.concat([sample.assign(source="random"), hand.assign(source="hand-picked")])
    study = study.sort_values(["source", "artist", "year", "title"],
                              ascending=[False, True, True, True]).reset_index(drop=True)
    checks.loc[len(checks)] = ("hand-picked songs added (not in the checks above)",
                               len(hand), "reported separately from the random sample")

    study.to_csv(DATA / "study_songs.csv", index=False)
    checks.to_csv(DATA / "sample_checks.csv", index=False)

    print(checks.to_string(index=False))
    print(f"\nChose {len(sample)} random + {len(hand)} hand-picked songs "
          f"-> {DATA / 'study_songs.csv'}")
    print(study.groupby(["artist", "source"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
