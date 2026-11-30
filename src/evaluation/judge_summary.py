import pandas as pd

judge = pd.read_csv("data/raw/judge_scores.csv")

summary = judge.groupby("model").agg(
    meaning_mean = ("meaning","mean"),
    meaning_median = ("meaning","median"),
    key_points_mean = ("key_points","mean"),
    key_points_median = ("key_points","median"),
    made_up_rate = ("made_up","mean")
)

print(summary.round(2))

print("\nmeaning scores:")
print(pd.crosstab(judge["model"], judge["meaning"]))
print("\nkey_points scores:")
print(pd.crosstab(judge["model"], judge["key_points"]))