import pandas as pd

RAW_PATH = "data/raw/annotations.csv"
MIN_FRAGMENT_WORDS = 4
MIN_VOTES = 0
SUGGESTION = "PROPOSED SUGGESTION"
MIN_EXPLANATION_WORDS = 8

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

def remove_section_headers(df):
    """Drop annotations whose fragment is only a label like [Chorus] or [Verse 2: Drake]."""
    fragment = df.fragment.str.strip()
    is_header = fragment.str.startswith("[") & fragment.str.endswith("]")
    print("section headers removed:", is_header.sum())
    return df[~is_header]

def remove_short_fragments(df):
    """Drop lyrics shorter than 4 words: ad-libs, producer tags, names."""
    fragment_words = df.fragment.str.split().str.len()
    too_short = fragment_words < MIN_FRAGMENT_WORDS
    print("short fragments removed:", too_short.sum())
    return df[~too_short]

def remove_low_votes(df):
    """Drop annotations with no votes, which are likely to be low-quality."""
    too_few = df.votes_total < MIN_VOTES
    print("annotations with too few votes removed:", too_few.sum())
    return df[~too_few]

def remove_suggestions(df):
    """Cut user suggestions out of the text; drop annotations that were only a suggestion."""
    df = df.copy()
    has_suggestion = df.body.str.contains(SUGGESTION)
    df["body"] = df.body.str.split(SUGGESTION).str[0].str.strip()
    df["word_count"] = df.body.str.split().str.len()
    print("annotations with a suggestion:", has_suggestion.sum())
    print("only a suggestion (removed):", (df.word_count == 0).sum())
    return df[df.word_count > 0]

def remove_short_explanations(df):
    """Drop explanations under 8 words: reactions, repeated lyrics, guesses."""
    too_short = df.word_count < MIN_EXPLANATION_WORDS
    print("short explanations removed:", too_short.sum())
    return df[~too_short]

def main():
    df = pd.read_csv(RAW_PATH)
    df = df[df.word_count >0]
    df = remove_links(df)
    df = remove_section_headers(df)
    df = remove_short_fragments(df)
    df = remove_low_votes(df)
    df = remove_suggestions(df)
    df = remove_short_explanations(df)
    dupes = find_duplicates(df)
    dupes.to_csv("data/raw/duplicates_to_check.csv", index=False)
    df = remove_duplicates(df)
    df = df.drop(columns=["is_description", "classification", "community","referent_id"]) 
    df.to_csv("data/raw/annotations_clean.csv", index=False)       
    print("annotations left:", len(df))

if __name__ == "__main__":
    main()