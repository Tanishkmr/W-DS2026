
import os
import time
from pathlib import Path

import lyricsgenius
import pandas as pd
from dotenv import load_dotenv

ARTISTS = [
    "Kendrick Lamar",
    "J. Cole",
    "Drake",
    "Tyler, the Creator",
    "Pusha T",
    "Nas",
    "Kanye West",
]

PER_PAGE = 50          
MAX_PAGES = 100       
ARTIST_DIR = Path("data/raw/artists")
OUT_PATH = Path("data/raw/songs.csv")


def get_client():
    load_dotenv()
    token = os.getenv("GENIUS_ACCESS_TOKEN")
    if not token:
        raise SystemExit("GENIUS_ACCESS_TOKEN is missing from .env")
    genius = lyricsgenius.Genius(token, timeout=15, retries=3)
    genius.verbose = False
    return genius


def find_artist_id(genius, name):
    artist = genius.search_artist(name, max_songs=0, get_full_info=False)
    if artist is None:
        print(f"  !! not found: {name}")
        return None

    data = artist.to_dict()
    artist_id = data.get("id")
    if artist_id is None:
        artist_id = int(artist.api_path.rstrip("/").split("/")[-1])

    print(f"  {name} -> id {artist_id} (Genius name: '{artist.name}')")
    return artist_id


def collect_songs(genius, artist_id):
    rows = []
    skipped_broken = 0

    for page in range(1, MAX_PAGES + 1):
        payload = genius.artist_songs(
            artist_id, per_page=PER_PAGE, page=page, sort="release_date"
        )
        songs = payload.get("songs") or []
        if not songs:
            break

        for s in songs:
            primary = s.get("primary_artist") or {}
            if not primary:
                skipped_broken += 1
                continue

            if primary.get("id") != artist_id:
                continue

            date_parts = s.get("release_date_components") or {}
            rows.append(
                {
                    "song_id": s.get("id"),
                    "title": s.get("title"),
                    "artist": primary.get("name"),
                    "release_date": s.get("release_date"),
                    "year": date_parts.get("year"),
                    "month": date_parts.get("month"),
                    "annotation_count": s.get("annotation_count"),
                    "pyongs": s.get("pyongs_count"),
                    "lyrics_state": s.get("lyrics_state"),
                    "url": s.get("url"),
                }
            )

        if payload.get("next_page") is None:
            break
        time.sleep(0.5)   

    if skipped_broken:
        print(f"  skipped {skipped_broken} pages with no main artist")
    return rows


def main():
    genius = get_client()
    ARTIST_DIR.mkdir(parents=True, exist_ok=True)

    for name in ARTISTS:
        print(f"\n{name}")
        artist_id = find_artist_id(genius, name)
        if artist_id is None:
            continue

        artist_file = ARTIST_DIR / f"{artist_id}.csv"
        if artist_file.exists():
            print(f"  already downloaded ({artist_file}), skipping")
            continue

        rows = collect_songs(genius, artist_id)
        pd.DataFrame(rows).to_csv(artist_file, index=False)
        print(f"  collected {len(rows)} songs -> saved to {artist_file}")

    files = sorted(ARTIST_DIR.glob("*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(df)} songs to {OUT_PATH}")
    print(df.groupby("artist").size().sort_values(ascending=False))


if __name__ == "__main__":
    main()