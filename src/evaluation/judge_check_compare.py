import pandas as pd

CHECK_FILE = "data/raw/judge_check.csv"
KEY_FILE = "data/raw/judge_check_key"

check = pd.read_csv(CHECK_FILE)
key = pd.read_csv(KEY_FILE)
both = check.merge(key, on="check_id")

both["me"] = both["my_made_up"].astype(str).str.lower() == "yes"
both["judge"] = both["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])

n = len(both)
agree = (both["me"] == both["judge"]).sum()

print(f"answers checked: {n}")
print(both["model"].value_counts().to_string())
print(f"\nagreement: {agree} of {n} ({agree / n:.0%})")

print("\n          judge: yes   judge: no")
print(f"me: yes   {((both.me) & (both.judge)).sum():>10}   {((both.me) & (~both.judge)).sum():>9}")
print(f"me: no    {((~both.me) & (both.judge)).sum():>10}   {((~both.me) & (~both.judge)).sum():>9}")

flagged = both[both["judge"]]
print(f"\nof the {len(flagged)} answers the judge flagged as made up, "
      f"you agreed on {flagged['me'].sum()}")

print("\n--- disagreements ---")
for _, row in both[both["me"] != both["judge"]].iterrows():
    print(f"\n#{row['check_id']} ({row['model']}) judge: {'yes' if row['judge'] else 'no'}, "
          f"you: {'yes' if row['me'] else 'no'}")
    print("lyric:", row["lyric"])
    print("judge's reason:", row["reason"])