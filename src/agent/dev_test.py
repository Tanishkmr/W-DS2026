import pandas as pd
from agent import explain

CLEAN = "data/raw/annotations_clean.csv"
EVAL_SET = "data/raw/eval_set.csv"
OUT = "data/raw/dev_test.csv"
SEED = 303   
N = 5

clean = pd.read_csv(CLEAN)
eval_set = pd.read_csv(EVAL_SET)

# only lyrics that are NOT in the 210 evaluation lyrics
dev = clean[~clean["annotation_id"].isin(eval_set["annotation_id"])]
sample = dev.sample(N, random_state=SEED)
TITLE = "title"

rows = []
for _, row in sample.iterrows():
    final = explain(row["fragment"], row["artist"], row[TITLE])

    print("\n" + "=" * 80)
    print(f"{row['artist']} - {row[TITLE]}")
    print("LYRIC: ", row["fragment"])
    print("\nGENIUS:", row["body"])
    print("\nAGENT: ", final["explanation"])
    print("\nsearches:", final["searched"])
    print("sources read:", len(final["results"]), "| rounds:", final["rounds"])

    rows.append({
        "annotation_id": row["annotation_id"],
        "answer": final["explanation"],
        "searches": final["searched"],
        "sources": [r["href"] for r in final["results"]],
    })

pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"\nsaved {OUT}")