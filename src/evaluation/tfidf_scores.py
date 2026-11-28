import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODELS = {"gemini": "data/raw/answers_gemini.csv",
          "qwen": "data/raw/answers_qwen.csv",
          "gptoss": "data/raw/answers_gptoss20B.csv"}
OUT_PATH = "data/processed/scores_tfidf.csv"
os.makedirs("data/processed", exist_ok=True)


def normalize(text):
    """Same spelling for everyone: lowercase, plain hyphens and quotes, single spaces."""
    text = str(text).lower()
    text = re.sub(r"[‐‑‒–—]", "-", text)
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"[“”]", '"', text)
    return re.sub(r"\s+", " ", text).strip()

eval_set = pd.read_csv("data/raw/eval_set.csv")[["annotation_id", "body"]]
pairs = []
for model, path in MODELS.items():
    answers = pd.read_csv(path).merge(eval_set, on="annotation_id")
    answers["model"] = model
    pairs.append(answers)
pairs = pd.concat(pairs, ignore_index=True)
genius_texts = [normalize(t) for t in pairs.body]
answer_texts = [normalize(t) for t in pairs.answer]

tfidf = TfidfVectorizer(stop_words="english")     
tfidf.fit(list(set(genius_texts)) + answer_texts)

genius_vectors = tfidf.transform(genius_texts)
answer_vectors = tfidf.transform(answer_texts)
pairs["tfidf"] = [cosine_similarity(genius_vectors[i], answer_vectors[i])[0, 0]
                  for i in range(len(pairs))]

scores = pairs[["annotation_id", "model", "tfidf"]]
scores.to_csv(OUT_PATH, index=False)
print(scores.groupby("model").tfidf.agg(["mean", "median"]).round(3).to_string())
print(f"\nSaved {len(scores)} scores to {OUT_PATH}")