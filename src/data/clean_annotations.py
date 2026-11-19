import pandas as pd

RAW_PATH = "data/raw/annotations.csv"

def find_duplicates(df):
    """Rows whose text appears more than once in the same song."""
    dupes = df[df.duplicated(subset=["song_id","fragment"], keep=False)]
    dupes = dupes.sort_values(["song_id","fragment"])
    print("rows sharing a text with another row in the same song:", len(dupes))
    print("extra copies (rows we would remove):",
          df.duplicated(subset=["song_id","fragment"]).sum())
    return dupes

def main():
    df = pd.read_csv(RAW_PATH)
    df = df[df.word_count >0]
    dupes = find_duplicates(df)
    dupes.to_csv("data/processed/duplicate_annotations.csv", index=False)


if __name__ == "__main__":
    main()