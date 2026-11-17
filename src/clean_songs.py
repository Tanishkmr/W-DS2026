"""
Step 2 - Clean the song catalogue.

Takes the raw Genius catalogue and removes everything that is not a usable,
officially released song with community annotations. Each rule is applied in
order and the number of songs it removes is recorded, so the report can show
exactly what was dropped and why.

Run from the project root:
    python src/clean_songs.py

Input:  data/raw/songs.csv
Output: data/processed/songs_clean.csv   (one row per kept song)
        data/processed/cleaning_log.csv  (how many songs each rule removed)

The output contains only metadata (titles, dates, counts, links), no lyrics,
so it can be committed to the public repository.
"""
import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/songs.csv")
OUT_DIR = Path("data/processed")
LAST_VALID_YEAR = 2026     
COPY_TAGS = (
    # remixes, live and alternate recordings
    "mixed|mix|remix|version|live|instrumental|reference|ref|demo|snippet|"
    "clean|explicit|extended|acapella|a cappella|edit|performance|excerpt|"
    "commercial|credits|short film|film|cinematic|dub|reprise|"
    # drafts, leaks and alternate takes ("Jail [V16]", "Controlla (Leak)")
    r"original|og|leak|unreleased|alternate|memo|v\d+|"
    # videos, deluxe re-issues, TV and radio sessions
    "video|music video|deluxe|oblcr|bonus verse|bonus disc|sessions|showcase|snl|tour|choir|"
    # fan translations ("New Slaves (Azərbaycanca Tərcümə)")
    "translation|tərcümə|traducción|tradução|übersetzung|traduzione|çeviri"
)
COPY_PATTERN = re.compile(
    rf"[\(\[][^\)\]]*\b(?:{COPY_TAGS})\b[^\)\]]*[\)\]]", re.IGNORECASE
)

# The same variant labels written without brackets:
COPY_OUTSIDE_PATTERN = re.compile(
    r"\s[-–]\s.*\b(?:version|sessions|edit|edited|remix)\b"    
    r"|\bnew version\b|\breferance track\b|\brough draft\b"    
    r"|\b(?:remix|refix|snippet|v\d+)\W*$",                    
    re.IGNORECASE,
)

# Whole words that mark a page that is not a song at all.
NON_SONG_WORDS = (
    "tracklist|tour dates|interview|speech|acceptance|skit|liner notes|"
    "notepad|press release|tweets?|twitter|letter|trailer|grammys|"
    r"beat \d+|"         # instrumental beat tapes: "Beat 1", "03 Beat 3"
    # lectures, statements and other spoken or written pages
    "lecture|rant|statement|response|comments on|speaks on|in his own words|"
    "documentary|episode|a conversation|phone conversation|conference call|"
    "photo shoot|cover story|facebook q&a|promo|single art|"
    "timeline|editor['’]s note|thank you note|instagram tribute|robb report|"
    "green box|setlists|school spirit dates|"
    # TV, award and concert performances
    "halftime show|bobbito show|tonight show|late show|snl|vmas|awards|"
    "medley|live at|irving plaza|benefit concert"
)
NON_SONG_PATTERN = re.compile(rf"\b(?:{NON_SONG_WORDS})\b", re.IGNORECASE)
TWEET_PATTERN = re.compile(r"\[[A-Z][a-z]+ \d{1,2}, \d{4}\]")

# Pages no rule can catch, found by reading every remaining title manually done by me
MANUAL_EXCLUSIONS_PATH = Path("data/manual_exclusions.csv")


BRACKETS = re.compile(r"[\(\[][^\)\]]*[\)\]]")

# A bracket that makes a title a *different* song, not a variant:
DISTINCT_BRACKET = re.compile(r"\b(part|pt\.?|interlude|intro|outro)\b", re.IGNORECASE)
GENERIC_TITLES = {"intro", "outro", "album intro", "interlude"}


def normalise_title(title):
    t = str(title).lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def song_key(title):

    title = str(title)
    base = normalise_title(BRACKETS.sub("", title))
    brackets = " ".join(BRACKETS.findall(title))
    if not brackets or base in GENERIC_TITLES or DISTINCT_BRACKET.search(brackets):
        return normalise_title(title)
    return base


def clean(df):
    log = [("Raw catalogue from Genius", len(df), 0)]

    def apply(rule_name, keep_mask):
        nonlocal df
        before = len(df)
        df = df[keep_mask].copy()
        log.append((rule_name, len(df), before - len(df)))

    apply("No release year (leaks, demos, unreleased material)",
          df["year"].notna())
    apply(f"Dated after {LAST_VALID_YEAR} (placeholder pages)",
          df["year"] <= LAST_VALID_YEAR)
    apply("Lyrics marked as unreleased",
          df["lyrics_state"] == "complete")
    apply("Copies of other songs (remix, live, mixed, version...)",
          ~df["title"].str.contains(COPY_PATTERN)
          & ~df["title"].str.contains(COPY_OUTSIDE_PATTERN))
    apply("Not a song (interview, tweet, speech, TV performance...)",
          ~df["title"].str.contains(NON_SONG_PATTERN)
          & ~df["title"].str.contains(TWEET_PATTERN))
    excluded = pd.read_csv(MANUAL_EXCLUSIONS_PATH)["song_id"]
    apply("Excluded after manual review (see data/manual_exclusions.csv)",
          ~df["song_id"].isin(excluded))
    apply("No annotations at all (nothing to compare against)",
          df["annotation_count"] > 0)
    
    df["song_key"] = df["title"].map(song_key)
    df["has_brackets"] = df["title"].str.contains(BRACKETS)
    before = len(df)
    df = (df.sort_values(["has_brackets", "annotation_count"], ascending=[True, False])
            .drop_duplicates(subset=["artist", "song_key"])
            .drop(columns=["song_key", "has_brackets"]))
    log.append(("Duplicate entries of the same song", len(df), before - len(df)))

    df["year"] = df["year"].astype(int)
    df = df.sort_values(["artist", "year", "title"]).reset_index(drop=True)
    log_df = pd.DataFrame(log, columns=["step", "songs_left", "songs_removed"])
    return df, log_df


def main():
    raw = pd.read_csv(RAW_PATH)
    songs, log_df = clean(raw)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    songs.to_csv(OUT_DIR / "songs_clean.csv", index=False)
    log_df.to_csv(OUT_DIR / "cleaning_log.csv", index=False)

    print(log_df.to_string(index=False))
    print(f"\nKept {len(songs)} songs -> {OUT_DIR / 'songs_clean.csv'}")
    print(songs.groupby("artist").size().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    main()
