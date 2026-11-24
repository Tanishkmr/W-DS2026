import pandas as pd

SEED = 2411            
PER_ARTIST = 30

df = pd.read_csv("data/raw/annotations_clean.csv")

#30 annotations for each artist as a sample -> 7 artists * 30 = 210 annotations in total (coherent with the power analysis)
eval_set = df.groupby("artist").sample(PER_ARTIST, random_state=SEED)
eval_set.to_csv("data/raw/eval_set.csv", index=False)

print(f"Saved {len(eval_set)} annotations to data/raw/eval_set.csv")
print(eval_set.artist.value_counts())