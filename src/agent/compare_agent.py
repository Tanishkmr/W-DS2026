import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.contingency_tables import cochrans_q
from statsmodels.stats.multitest import multipletests

part1 = pd.read_csv("data/raw/judge_scores.csv")
part2 = pd.read_csv("data/raw/judge_scores_agent.csv")

gemini = part1[part1["model"] == "gemini"].set_index("annotation_id")
agent = part2[part2["model"] == "agent"].set_index("annotation_id")

# only lyrics judged in both, so the comparison is on the same 210 lyrics
common = gemini.index.intersection(agent.index)
gemini, agent = gemini.loc[common], agent.loc[common]
print(f"lyrics compared: {len(common)}\n")

for df in (gemini, agent):
    df["made_up"] = df["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])

# ---------- averages ----------
summary = pd.DataFrame({
    "Gemini (lyric only)": [gemini["meaning"].mean(), gemini["key_points"].mean(), gemini["made_up"].mean() * 100],
    "Agent (lyric + web)": [agent["meaning"].mean(), agent["key_points"].mean(), agent["made_up"].mean() * 100],
}, index=["meaning (1-5)", "key points (1-5)", "made up (%)"])
print(summary.round(2), "\n")

# ---------- lyric by lyric: did the agent do better, the same, or worse? ----------
for measure in ["meaning", "key_points"]:
    diff = agent[measure] - gemini[measure]
    print(f"{measure}: agent better on {(diff > 0).sum()}, same on {(diff == 0).sum()}, "
          f"worse on {(diff < 0).sum()} lyrics")
print()

# ---------- statistical tests (same tests as Part 1) ----------
rows = []
for measure in ["meaning", "key_points"]:
    u, p = mannwhitneyu(agent[measure], gemini[measure], alternative="two-sided")
    effect = u / (len(agent) * len(gemini))  # chance a random agent answer scores higher
    rows.append({"measure": measure, "test": "Mann-Whitney", "p_value": p, "effect_size": effect})

table = pd.DataFrame({"gemini": gemini["made_up"].astype(int), "agent": agent["made_up"].astype(int)})
result = cochrans_q(table, return_object=True)  # with 2 groups this is the same as McNemar's test
rows.append({"measure": "made_up", "test": "Cochran's Q", "p_value": result.pvalue, "effect_size": None})

tests = pd.DataFrame(rows)
tests["p_holm"] = multipletests(tests["p_value"], method="holm")[1]
tests["significant"] = tests["p_holm"] < 0.05
print(tests.round(4).to_string(index=False))

tests.to_csv("data/processed/agent_vs_gemini_tests.csv", index=False)
print("\nsaved data/processed/agent_vs_gemini_tests.csv")