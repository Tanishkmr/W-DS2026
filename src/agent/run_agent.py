import json
import os
import pandas as pd
from agent import explain

EVAL_SET = "data/raw/eval_set.csv"
OUT = "data/raw/answers_agent.csv"
MAX_EMPTY_IN_A_ROW = 3  # stop if search keeps returning nothing (probably blocked)

eval_set = pd.read_csv(EVAL_SET)

# resume: skip lyrics that already have an answer
done = set()
if os.path.exists(OUT):
    done = set(pd.read_csv(OUT)["annotation_id"])
todo = eval_set[~eval_set["annotation_id"].isin(done)]
print(f"{len(done)} already done, {len(todo)} to go")

empty_in_a_row = 0

for i, (_, row) in enumerate(todo.iterrows(), start=1):
    print(f"\n[{i}/{len(todo)}] {row['artist']} - {row['title']}")

    try:
        final = explain(row["fragment"], row["artist"], row["title"])
    except Exception as error:  # e.g. Gemini 503 / 429: skip, the next run will retry it
        print(f"   skipped ({error})")
        continue

    # no sources at all = search was blocked: don't save a context-free answer
    if len(final["results"]) == 0:
        empty_in_a_row += 1
        print(f"   no sources found ({empty_in_a_row} in a row), not saved")
        if empty_in_a_row >= MAX_EMPTY_IN_A_ROW:
            print("\nSearch seems blocked. Stopping. Wait a while and run again: it will resume.")
            break
        continue
    empty_in_a_row = 0

    answer = pd.DataFrame([{
        "annotation_id": row["annotation_id"],
        "answer": final["explanation"],
        "rounds": final["rounds"],
        "searches": json.dumps(final["searched"]),
        "sources": json.dumps([
            {"title": r["title"], "href": r["href"], "body": r["body"]} for r in final["results"]
        ]),
    }])
    # add one row at a time, so nothing is lost if the run stops
    answer.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"   saved ({final['rounds']} rounds, {len(final['results'])} sources)")

print("\ndone")