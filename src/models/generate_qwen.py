import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

MODEL = "qwen/qwen3.8-27b"
API_KEY_NAME = "GROQ_API_KEY"
BASE_URL = "https://api.groq.com/openai/v1"
ANSWERS_PATH = "data/raw/answers_qwen.csv"
PAUSE = 3
# ----------------------------------------------------

EVAL_PATH = "data/raw/eval_set.csv"
INSTRUCTIONS = (
    "You explain song lyrics. "
    "Explain the meaning of the lyrics you are given: wordplay, slang, "
    "references to people, places, songs or events, and what the artist means. "
    "Write one short paragraph of 2 to 4 sentences, in English. "
    "Do not repeat the lyrics. "
    "Even if the lyrics are short or incomplete, always give your best "
    "interpretation; never ask for more text."
)
load_dotenv()
client = OpenAI(api_key=os.getenv(API_KEY_NAME), base_url=BASE_URL)

eval_set = pd.read_csv(EVAL_PATH)
if os.path.exists(ANSWERS_PATH):
    done = set(pd.read_csv(ANSWERS_PATH).annotation_id)
else:
    done = set()
print(f"{MODEL}: {len(done)} already answered, {len(eval_set) - len(done)} to go")

for _, row in eval_set.iterrows():
    if row["annotation_id"] in done:
        continue

    question = f"Explain these lyrics from a rap song:\n{row['fragment']}"
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": INSTRUCTIONS},
                      {"role": "user", "content": question}],
            temperature=0,
        )
        answer = response.choices[0].message.content
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    except Exception as error:
        print(f"  error on {row['annotation_id']}: {error}")
        print("  waiting 60 seconds, then moving on (run again later to retry)")
        time.sleep(60)
        continue

    # 4. Save this answer right away, as one new row
    new_row = pd.DataFrame([{"annotation_id": row["annotation_id"], "answer": answer}])
    new_row.to_csv(ANSWERS_PATH, mode="a", index=False,
                   header=not os.path.exists(ANSWERS_PATH))
    print(f"  {row['annotation_id']}: done ({response.usage.total_tokens} tokens)")
    time.sleep(PAUSE)

print("Finished.")