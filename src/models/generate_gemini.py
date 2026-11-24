import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

MODEL = "gemini-3.5-flash-lite" 
API_KEY_NAME = "GEMINI_API_KEY"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
ANSWERS_PATH = "data/raw/answers_gemini.csv"
PAUSE = 7          # seconds between requests, to stay under the free limit
# ----------------------------------------------------

EVAL_PATH = "data/raw/eval_set.csv"
Def_prompt = (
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

# Load the 210 lyrics 
eval_set = pd.read_csv(EVAL_PATH)
if os.path.exists(ANSWERS_PATH):
    done = set(pd.read_csv(ANSWERS_PATH).annotation_id)
else:
    done = set()
print(f"{MODEL}: {len(done)} already answered, {len(eval_set) - len(done)} to go")

#Ask the model about each lyric, one at a time
for _, row in eval_set.iterrows():
    if row["annotation_id"] in done:
        continue

    question = f"Explain these lyrics from a rap song:\n{row['fragment']}"
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": Def_prompt},
                      {"role": "user", "content": question}],
            temperature=0,
        )
        answer = response.choices[0].message.content
        # some models write their "thinking" between <think> tags: remove it
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
    except Exception as error:
        print(f"  error on {row['annotation_id']}: {error}")
        print("  waiting 60 seconds, then moving on (run again later to retry)")
        time.sleep(60)
        continue

    new_row = pd.DataFrame([{"annotation_id": row["annotation_id"], "answer": answer}])
    new_row.to_csv(ANSWERS_PATH, mode="a", index=False,
                   header=not os.path.exists(ANSWERS_PATH))
    print(f"  {row['annotation_id']}: done")
    time.sleep(PAUSE)

print("Finished.")
