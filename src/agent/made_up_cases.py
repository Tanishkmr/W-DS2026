import json
import pandas as pd

part1 = pd.read_csv("data/raw/judge_scores.csv")
part2 = pd.read_csv("data/raw/judge_scores_agent.csv")
answers = pd.read_csv("data/raw/answers_agent.csv").set_index("annotation_id")
eval_set = pd.read_csv("data/raw/eval_set.csv").set_index("annotation_id")

gemini = part1[part1["model"] == "gemini"].set_index("annotation_id")
agent = part2.set_index("annotation_id")
for df in (gemini, agent):
    df["made_up"] = df["made_up"].astype(str).str.lower().isin(["true", "1", "1.0"])

# the agent made something up, Gemini alone did not
new_cases = agent[agent["made_up"] & ~gemini.loc[agent.index, "made_up"]].index
print(f"{len(new_cases)} lyrics where only the agent was flagged as made up\n")

for aid in new_cases[:10]:  # show the first 10
    sources = json.loads(answers.loc[aid, "sources"])
    sites = sorted({s["href"].split("/")[2].replace("www.", "") for s in sources})
    print("=" * 80)
    print(f"{eval_set.loc[aid, 'artist']} - {eval_set.loc[aid, 'title']}")
    print("JUDGE'S REASON:", agent.loc[aid, "reason"])
    print("AGENT:", answers.loc[aid, "answer"])
    print("SOURCES:", ", ".join(sites))