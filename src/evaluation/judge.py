import json
import os
import re
import time

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

JUDGE = "nvidia/nemotron-3-ultra-550b-a55b"  
MODELS = {"gemini": "data/raw/answers_gemini.csv",
          "qwen": "data/raw/answers_qwen.csv",
          "gptoss": "data/raw/answers_gptoss20B.csv"}
OUT_PATH = "data/raw/judge_scores.csv"   
PAUSE = 10

INSTRUCTIONS = """You are evaluating explanations of rap lyrics.
You receive the lyrics, a REFERENCE explanation written by human experts,
and a CANDIDATE explanation. Judge the candidate against the reference.

Give three scores:
- meaning (1-5): does the candidate convey the same main meaning as the reference?
  1 = different or opposite meaning, 3 = partly the same, 5 = same meaning
  (different words are fine).
- key_points (1-5): does the candidate mention the specific points the reference
  explains (wordplay, references to people, places, songs or events, slang)?
  1 = none of them, 3 = some, 5 = all the important ones.
- made_up (true/false): does the candidate state facts that are false or that
  contradict the reference (wrong people, events, songs, places)?
  Interpretations are not facts: only mark true for factual claims.

Reply ONLY with JSON, like:
{"meaning": 3, "key_points": 2, "made_up": false, "reason": "one short sentence"}"""

load_dotenv()
client = OpenAI(api_key=os.getenv("NVIDIA_API_KEY"),
                base_url="https://integrate.api.nvidia.com/v1",
                timeout=90, max_retries=0)   # fail fast instead of silent retries

eval_set = pd.read_csv("data/raw/eval_set.csv").set_index("annotation_id")
if os.path.exists(OUT_PATH):
    old = pd.read_csv(OUT_PATH)
    done = set(zip(old.annotation_id, old.model))
else:
    done = set()

print(f"Judging with {JUDGE}: {len(done)} already done. Waiting for the first answer...")
total_tokens = 0

for model, path in MODELS.items():
    answers = pd.read_csv(path)
    for row in answers.itertuples():
        if (row.annotation_id, model) in done:
            continue
        item = eval_set.loc[row.annotation_id]
        question = (f"LYRICS:\n{item['fragment']}\n\n"
                    f"REFERENCE:\n{item['body']}\n\n"
                    f"CANDIDATE:\n{row.answer}")
        start = time.time()
        try:
            response = client.chat.completions.create(
                model=JUDGE,
                messages=[{"role": "system", "content": INSTRUCTIONS},
                          {"role": "user", "content": question}],
                temperature=0,
            )
            text = response.choices[0].message.content
            verdict = json.loads(re.search(r"\{.*\}", text, re.DOTALL).group())
            total_tokens += response.usage.total_tokens
        except Exception as error:
            print(f"  error on {model} {row.annotation_id}: {error}")
            print("  waiting 30 seconds, then moving on (run again later to retry)")
            time.sleep(30)
            continue

        new_row = pd.DataFrame([{"annotation_id": row.annotation_id, "model": model,
                                 "meaning": verdict["meaning"],
                                 "key_points": verdict["key_points"],
                                 "made_up": verdict["made_up"],
                                 "reason": verdict.get("reason", "")}])
        new_row.to_csv(OUT_PATH, mode="a", index=False,
                       header=not os.path.exists(OUT_PATH))
        print(f"  {model} {row.annotation_id}: {verdict['meaning']}/{verdict['key_points']}"
              f"/{'made up' if verdict['made_up'] else 'ok'} ({time.time() - start:.0f}s, "
              f"{response.usage.total_tokens} tokens, {total_tokens} this session)")
        time.sleep(PAUSE)

print("Finished.")