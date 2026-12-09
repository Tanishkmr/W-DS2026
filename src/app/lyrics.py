import re
import requests

# a timed line looks like: [01:23.45] the lyric text
LRC_LINE = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)")


def get_timed_lyrics(artist, song):
    """Return the song's lines as a list of {"time": seconds, "text": line}, from LRCLIB."""
    response = requests.get(
        "https://lrclib.net/api/search",
        params={"artist_name": artist, "track_name": song},
        timeout=15,
    )
    response.raise_for_status()

    for result in response.json():
        if not result.get("syncedLyrics"):
            continue  # skip versions without timestamps
        lines = []
        for raw in result["syncedLyrics"].split("\n"):
            match = LRC_LINE.match(raw.strip())
            if match and match.group(3).strip():  # skip empty (instrumental) lines
                minutes, seconds, text = match.groups()
                lines.append({"time": int(minutes) * 60 + float(seconds), "text": text.strip()})
        return lines
    return []