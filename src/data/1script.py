import textwrap
import pandas as pd

CLEAN_PATH = "data/raw/annotations_clean.csv"
MAX_WORDS = 9       
WIDTH = 90              


def show(row, number):
    """Print one annotation as a small block."""
    lyric = " / ".join(line.strip() for line in row.fragment.splitlines())   # one line
    print(f"#{number}  {row.artist} - {row.title} ({row.year})")
    print(f"    {row.word_count} words | {row.votes_total} votes | {row.state}")
    print(textwrap.fill(lyric, WIDTH, initial_indent="    Lyric:       ",
                        subsequent_indent="                 "))
    print(textwrap.fill(row.body, WIDTH, initial_indent="    Explanation: ",
                        subsequent_indent="                 "))
    print()


def main():
    df = pd.read_csv(CLEAN_PATH)
    short = df[df.word_count < MAX_WORDS].sort_values(["word_count", "votes_total"])

    print(f"{len(short)} explanations shorter than {MAX_WORDS} words "
          f"(out of {len(df):,}), shortest first\n")
    for number, row in enumerate(short.itertuples(), start=1):
        show(row, number)


if __name__ == "__main__":
    main()