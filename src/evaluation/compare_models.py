import os
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests

LEXICAL = "data/processed/scores_lexical.csv"
TFIDF = "data/processed/scores_tfidf.csv"
SEMANTIC = "data/processed/scores_semantic.csv"
JUDGE = "data/raw/judge_scores.csv"
OUT = "data/processed/statistical_tests.csv"

MODELS = ["gemini", "qwen", "gptoss"]
PAIRS = [("gemini", "qwen"), ("gemini", "gptoss"), ("qwen", "gptoss")]

# metrics that are scores (numbers) -> Kruskal-Wallis + Mann-Whitney
SCORE_METRICS = {
    "meaning": "Judge meaning",
    "key_points": "Judge key points",
    "sentence_embed": "Sentence-BERT",
    "tfidf": "TF-IDF",
    "rouge1": "ROUGE-1",
}

# metrics that are yes/no -> Cochran's Q
YES_NO_METRICS = {
    "made_up": "Judge made up",
    "bm25_top1": "BM25 top-1",
}

# put all scores side by side: one row per lyric + model
scores = pd.read_csv(LEXICAL)
scores = scores.merge(pd.read_csv(TFIDF), on=["annotation_id", "model"])
scores = scores.merge(pd.read_csv(SEMANTIC), on=["annotation_id", "model"])
scores = scores.merge(pd.read_csv(JUDGE), on=["annotation_id", "model"])

# make sure yes/no columns are real True/False (they can be read as text)
for column in YES_NO_METRICS:
    scores[column] = scores[column].astype(str).str.lower().isin(["true", "1", "1.0"])

rows = []

# 1) score metrics
for column, name in SCORE_METRICS.items():
    groups = [scores[scores["model"] == m][column] for m in MODELS]

    # is there any difference among the 3 models?
    stat, p = kruskal(*groups)
    rows.append({"metric": name, "test": "Kruskal-Wallis", "comparison": "all 3 models",
                 "p_value": p, "effect_size": None})

    # which pair differs?
    for a, b in PAIRS:
        x = scores[scores["model"] == a][column]
        y = scores[scores["model"] == b][column]
        u, p = mannwhitneyu(x, y, alternative="two-sided")
        # effect size: chance that a random answer of A scores higher than one of B
        effect = u / (len(x) * len(y))
        rows.append({"metric": name, "test": "Mann-Whitney", "comparison": f"{a} vs {b}",
                     "p_value": p, "effect_size": effect})

# 2) yes/no metrics
for column, name in YES_NO_METRICS.items():
    # one row per lyric, one column per model, values 0/1
    table = scores.pivot(index="annotation_id", columns="model", values=column)[MODELS].astype(int)
    result = cochrans_q(table, return_object=True)
    rates = ", ".join(f"{m} {table[m].mean():.0%}" for m in MODELS)
    rows.append({"metric": name, "test": "Cochran's Q", "comparison": rates,
                 "p_value": result.pvalue, "effect_size": None})

results = pd.DataFrame(rows)

# many tests at once -> stricter threshold (Holm correction)
results["p_holm"] = multipletests(results["p_value"], method="holm")[1]
results["significant"] = results["p_holm"] < 0.05

os.makedirs("data/processed", exist_ok=True)
results.to_csv(OUT, index=False)

pd.set_option("display.width", 200)
print(results.round(4).to_string(index=False))
print(f"\nsaved {OUT}")