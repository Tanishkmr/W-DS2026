import textwrap
import pandas as pd

CHECK_FILE = "data/raw/judge_check.csv"

check = pd.read_csv(CHECK_FILE, dtype={"my_made_up": str, "my_note": str})
check["my_made_up"] = check["my_made_up"].fillna("")
check["my_note"] = check["my_note"].fillna("")


def show(title, text):
    print(f"\n--- {title} ---")
    print(textwrap.fill(str(text), width=90))


for i, row in check.iterrows():
    if row["my_made_up"] != "":
        continue  # already rated

    print("\n" + "=" * 90)
    print(f"ANSWER {row['check_id']} of {len(check)}")
    show("LYRIC", row["lyric"])
    show("GENIUS", row["genius"])
    show("MODEL ANSWER", row["answer"])

    choice = ""
    while choice not in ["y", "n", "u"]:
        choice = input("\nDoes the answer make up a fact? y = yes, n = no, u = unsure: ").strip().lower()

    note = input("Note (optional, press Enter to skip): ").strip()

    if choice == "u":
        check.at[i, "my_made_up"] = "no"
        check.at[i, "my_note"] = ("unsure. " + note).strip()
    else:
        check.at[i, "my_made_up"] = "yes" if choice == "y" else "no"
        check.at[i, "my_note"] = note

    check.to_csv(CHECK_FILE, index=False)  # save after every answer

print("\nAll 20 rated, saved to", CHECK_FILE)