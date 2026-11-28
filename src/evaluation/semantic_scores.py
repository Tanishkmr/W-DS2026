import re

import pandas as pd
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

MODELS = {"gemini": "data/raw/answers_gemini.csv",
          "qwen": "data/raw/answers_qwen.csv",
          "gptoss": "data/raw/answers_gptoss20B.csv"}
OUT_PATH = "data/processed/scores_semantic.csv"

EMBEDDERS = {
    "word_vectors": "sentence-transformers/average_word_embeddings_glove.6B.300d",
    "sentence_embed": "sentence-transformers/all-MiniLM-L6-v2",
}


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

#For each embedder: turn texts into vectors, compare each answer with its Genius text
for name, model_name in EMBEDDERS.items():
    print(f"Loading {name} ({model_name})...")
    embedder = SentenceTransformer(model_name, device="cpu")  
    genius_vectors = embedder.encode(genius_texts, show_progress_bar=True)
    answer_vectors = embedder.encode(answer_texts, show_progress_bar=True)
    # cosine similarity of each answer with ITS OWN Genius annotation (same row)
    pairs[name] = [float(cos_sim(g, a)) for g, a in zip(genius_vectors, answer_vectors)]

scores = pairs[["annotation_id", "model"] + list(EMBEDDERS)]
scores.to_csv(OUT_PATH, index=False)
print(scores.groupby("model")[list(EMBEDDERS)].agg(["mean", "median"]).round(3).to_string())
print(f"\nSaved {len(scores)} scores to {OUT_PATH}")
