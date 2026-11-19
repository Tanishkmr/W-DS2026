import json
import os
import time
from pathlib import Path

import lyricsgenius
import pandas as pd
from dotenv import load_dotenv

STUDY_PATH = Path("data/processed/study_songs.csv")
CACHE_DIR = Path("data/raw/annotations")
OUT_PATH = Path("data/raw/annotations.csv")
PER_PAGE = 50                     


def get_client():
    load_dotenv()
    token = os.getenv("GENIUS_ACCESS_TOKEN")
    if not token:
        raise SystemExit("GENIUS_ACCESS_TOKEN is missing from .env")
    genius = lyricsgenius.Genius(token, timeout=15, retries=3)
    genius.verbose = False
    return genius


def fetch_referents(genius, song_id):
    referents = []
    page = 1
    while True:
        response = genius.referents(song_id=song_id, per_page=PER_PAGE,
                                    page=page, text_format="plain")
        batch = response.get("referents") or []
        referents.extend(batch)
        if len(batch) < PER_PAGE:
            return referents
        page += 1
        time.sleep(0.5)           


def _plain(text_field):
    if isinstance(text_field, dict):
        return (text_field.get("plain") or "").strip()
    return (text_field or "").strip()


def flatten(song, referents):
    rows = []
    for ref in referents:
        for ann in ref.get("annotations") or []:
            body = _plain(ann.get("body"))
            rows.append({
                "song_id": song.song_id,
                "artist": song.artist,
                "title": song.title,
                "year": song.year,
                "source": song.source,
                "referent_id": ref.get("id"),
                "is_description": bool(ref.get("is_description")),
                "classification": ref.get("classification"),
                "fragment": (ref.get("fragment") or "").strip(),
                "annotation_id": ann.get("id"),
                "body": body,
                "word_count": len(body.split()),
                "votes_total": ann.get("votes_total"),
                "verified": bool(ann.get("verified")),
                "state": ann.get("state"),
                "pinned": bool(ann.get("pinned")),
                "community": bool(ann.get("community")),
                "n_authors": len(ann.get("authors") or []),
            })
    return rows


def main():
    songs = pd.read_csv(STUDY_PATH)
    genius = get_client()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for i, song in enumerate(songs.itertuples(), start=1):
        cache = CACHE_DIR / f"{song.song_id}.json"
        if cache.exists():
            continue
        referents = fetch_referents(genius, song.song_id)
        cache.write_text(json.dumps(referents), encoding="utf-8")
        downloaded += 1
        print(f"  [{i}/{len(songs)}] {song.artist} - {song.title}: "
              f"{len(referents)} annotated fragments")
        time.sleep(0.5)
    print(f"\nDownloaded {downloaded} songs, "
          f"{len(songs) - downloaded} were already saved.")

    rows = []
    for song in songs.itertuples():
        referents = json.loads((CACHE_DIR / f"{song.song_id}.json").read_text(encoding="utf-8"))
        rows.extend(flatten(song, referents))
    annotations = pd.DataFrame(rows)
    annotations.to_csv(OUT_PATH, index=False)

    lines = annotations[~annotations.is_description]
    print(f"\nSaved {len(annotations)} annotations to {OUT_PATH}")
    print(f"  song descriptions ('About' texts): {int(annotations.is_description.sum())}")
    print(f"  annotations on lyric lines:        {len(lines)}")
    print(f"  verified by the artist:            {int(lines.verified.sum())}")
    print(f"  median length:                     {lines.word_count.median():.0f} words")
    print(f"  songs with no line annotations:    "
          f"{len(set(songs.song_id) - set(lines.song_id))}")


if __name__ == "__main__":
    main()