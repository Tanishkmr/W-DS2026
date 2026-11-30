import pandas as pd

judge = pd.read_csv("data/raw/judge_scores.csv")
eval_set = pd.read_csv("data/raw/eval_set.csv")

print("rows:", len(judge), "(should be 630)")
print(judge["model"].value_counts())

# lyrics with no judge score, per model
for model in ["gemini", "qwen", "gptoss"]:
    done = set(judge[judge["model"] == model]["annotation_id"])
    missing = set(eval_set["annotation_id"]) - done
    print(model, "missing:", len(missing))

# same lyric + model judged twice
print("duplicates:", judge.duplicated(subset=["annotation_id", "model"]).sum())

# empty scores (judge reply not parsed)
print("empty scores:")
print(judge[["meaning", "key_points", "made_up"]].isna().sum())