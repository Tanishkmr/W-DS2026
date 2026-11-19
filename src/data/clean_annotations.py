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


LINK = r"https?://\S+|www\.\S+"

def remove_links(df):
    df = df.copy()
    has_link = df.body.str.contains(LINK)
    df["body"] = (df.body.str.replace(LINK, "", regex=True)
                         .str.replace(r"\s+", " ", regex=True)
                         .str.strip())
    df["word_count"] = df.body.str.split().str.len()
    return df[df.word_count > 0]

def remove_duplicates(df):
    """Keep only one copy of each text in each song."""
    df = df.copy()
    df["reviewed"] = df.state.isin(["accepted", "verified"])
    before = len(df)
    df = (df.sort_values(["verified", "reviewed", "votes_total"], ascending=False)
        .drop_duplicates(subset=["song_id", "fragment"]))
    print("duplicates removed:", before - len(df))
    return df

def main():
    df = pd.read_csv(RAW_PATH)
    df = df[df.word_count >0]
    df = remove_links(df)
    dupes = find_duplicates(df)
    dupes.to_csv("data/raw/duplicates_to_check.csv", index=False)
    df = remove_duplicates(df)
    df.to_csv("data/raw/annotations_clean.csv", index=False)       
    print("annotations left:", len(df))

if __name__ == "__main__":
    main()