import re

import pandas as pd
import sacrebleu
from rank_bm25 import BM25Okapi
from rouge_score import rouge_scorer

MODELS = {"gemini": "data/raw/answers_gemini.csv",
          "qwen": "data/raw/answers_qwen.csv",
          "gptoss": "data/raw/answers_gptoss20B.csv"}
OUT_PATH = "data/processed/scores_lexical.csv"


def normalize(text):
    """Same spelling for everyone: lowercase, plain hyphens and quotes, single spaces."""
    text = str(text).lower()
    text = re.sub(r"[‐‑‒–—]", "-", text)   # all dashes -> -
    text = re.sub(r"[‘’]", "'", text)                     # curly ' -> '
    text = re.sub(r"[“”]", '"', text)                     # curly " -> "
    return re.sub(r"\s+", " ", text).strip()


def words(text):
    """Split a normalized text into words (letters and numbers only)."""
    return re.findall(r"[a-z0-9']+", text)

eval_set = pd.read_csv("data/raw/eval_set.csv")
genius = {row.annotation_id: normalize(row.body) for row in eval_set.itertuples()}

# BM25 search index over all 210 Genius annotations
ids = list(genius.keys())
bm25 = BM25Okapi([words(genius[i]) for i in ids])

rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

rows = []
for model, path in MODELS.items():
    answers = pd.read_csv(path)
    for row in answers.itertuples():
        reference = genius[row.annotation_id]
        answer = normalize(row.answer)

        r = rouge.score(reference, answer)
        bleu = sacrebleu.sentence_bleu(answer, [reference]).score

        # where does the right Genius annotation rank when we search with the answer?
        search_scores = bm25.get_scores(words(answer))
        ranking = sorted(range(len(ids)), key=lambda k: search_scores[k], reverse=True)
        rank = ranking.index(ids.index(row.annotation_id)) + 1

        rows.append({"annotation_id": row.annotation_id, "model": model,
                     "rouge1": r["rouge1"].fmeasure, "rouge2": r["rouge2"].fmeasure,
                     "rougeL": r["rougeL"].fmeasure, "bleu": bleu,
                     "bm25_rank": rank, "bm25_top1": rank == 1,
                     "bm25_rr": 1 / rank})

scores = pd.DataFrame(rows)
scores.to_csv(OUT_PATH, index=False)

summary = scores.groupby("model").agg(
    rouge1=("rouge1", "mean"), rouge2=("rouge2", "mean"), rougeL=("rougeL", "mean"),
    bleu=("bleu", "mean"), bm25_top1=("bm25_top1", "mean"), bm25_mrr=("bm25_rr", "mean"))
print(summary.round(3).to_string())
print(f"\nSaved {len(scores)} scores to {OUT_PATH}")