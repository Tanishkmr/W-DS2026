import pandas as pd

JUDGE = "data/raw/judge_scores.csv"
EVAL_SET = "data/raw/eval_set.csv"
MODELS = ["gemini","qwen","gptoss20B"]
SEED = 6767

CHECK_FILE = "data/raw/judge_check.csv"
KEY_FILE = "data/raw/judge_check_key" 

judge = pd.read_csv(JUDGE)
judge["made_up"] = judge["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])

# 10 answers the judge flagged as made up + 10 it did not
flagged = judge[judge["made_up"]].sample(10, random_state=SEED)
not_flagged = judge[~judge["made_up"]].sample(10, random_state=SEED)
sample = pd.concat([flagged, not_flagged])

# add the model's answer
answers = []
for model in MODELS:
    df = pd.read_csv(f"data/raw/answers_{model}.csv")
    df["model"] = model
    answers.append(df)
answers = pd.concat(answers)
sample = sample.merge(answers, on=["annotation_id", "model"])

# add the lyric and the Genius annotation
eval_set = pd.read_csv(EVAL_SET)[["annotation_id", "fragment", "body"]]
sample = sample.merge(eval_set, on="annotation_id")

# shuffle so flagged / not flagged are mixed, and give each row a number
sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
sample["check_id"] = sample.index + 1

# file for you: no model name, no judge verdict
check = sample[["check_id", "fragment", "body", "answer"]].rename(
    columns={"fragment": "lyric", "body": "genius"}
)
check["my_made_up"] = ""
check["my_note"] = ""
check.to_csv(CHECK_FILE, index=False)

# hidden key, used later to compare with the judge
sample[["check_id", "annotation_id", "model", "made_up", "reason"]].to_csv(KEY_FILE, index=False)

print(f"saved {CHECK_FILE} (20 rows to rate) and {KEY_FILE} (don't open yet)")