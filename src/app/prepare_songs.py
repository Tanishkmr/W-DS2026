import json
import os
import sys
import time

from live_agent import baseline, explain
from lyrics import get_timed_lyrics
from songs import SONGS

APP_DATA = os.path.join("data", "app")
PAUSE = 7   # seconds between lines, to stay under the free Gemini limit

LINES = {
    "PRIDE.": [1, 5, 12, 20, 33],
    "Gorgeous": [4, 9, 15, 22, 30],
}


def load_or_fetch_lyrics(info):
    path = os.path.join(APP_DATA, info["lyrics_file"])
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    lines = get_timed_lyrics(info["artist"], info["song"])
    with open(path, "w") as f:
        json.dump(lines, f, ensure_ascii=False, indent=1)
    return lines


def main():
    os.makedirs(APP_DATA, exist_ok=True)
    for name, info in SONGS.items():
        lines = load_or_fetch_lyrics(info)
        print(f"\n=== {name} ({len(lines)} lines) ===")

        if "--list" in sys.argv:
            for i, line in enumerate(lines):
                print(f"{i:3d}  {int(line['time'] // 60)}:{int(line['time'] % 60):02d}  {line['text']}")
            continue

        out_path = os.path.join(APP_DATA, info["file"])
        saved = {}
        if os.path.exists(out_path):
            with open(out_path) as f:
                saved = json.load(f)

        for i in LINES[name]:
            if str(i) in saved:
                continue
            lyric = lines[i]["text"]
            print(f"  line {i}: {lyric}")
            try:
                result = explain(lyric, info["artist"], info["song"])
                saved[str(i)] = {"text": lyric,
                                 "explanation": result["explanation"],
                                 "sources": result["sources"],
                                 "baseline": baseline(lyric)}
            except Exception as error:
                print(f"    error: {error} (run again later to retry)")
                time.sleep(60)
                continue
            with open(out_path, "w") as f:  # save after every line
                json.dump(saved, f, ensure_ascii=False, indent=1)
            print(f"    done in {result['seconds']} s, {len(result['sources'])} sources")
            time.sleep(PAUSE)

    if "--list" in sys.argv:
        print("\nNow put the line numbers you want in LINES, then run without --list.")


if __name__ == "__main__":
    main()
