"""
Show every chart we made so far (Part 1 + effect sizes) on one page.
Skips the new charts in figures/final.

Run from the project root:
    python src/visualization/show_all_charts.py            # just show what is in figures/
    python src/visualization/show_all_charts.py --rebuild  # re-run every chart script first
"""

import subprocess
import sys
import webbrowser
from pathlib import Path

FIGURES = Path("figures")
SCRIPTS = Path("src/visualization")
OUT = FIGURES / "all_old_charts.html"

# scripts that are NOT the old charts
SKIP_SCRIPTS = {"final_charts.py", "show_all_charts.py"}
# pages that are galleries, not charts
SKIP_PAGES = {"all_charts.html", "all_old_charts.html"}
# charts we decided not to use:
#   bar charts of means, replaced by box plots and dot + interval charts (slides: no bar plots for means)
#   the first recent-vs-older charts, replaced by recent_songs_judge + older_songs_judge
DROPPED = {"rouge_scores", "bleu_scores", "tfidf_scores", "word_vectors_scores",
           "sentence_bert_scores", "answer_lengths",
           "recent_vs_older_scores", "recent_vs_older_made_up"}


# 1. optionally re-run every *_chart.py so the figures are up to date
if "--rebuild" in sys.argv:
    for script in sorted(SCRIPTS.glob("*_chart.py")):
        if script.name in SKIP_SCRIPTS:
            continue
        print("running", script.name)
        result = subprocess.run([sys.executable, str(script)])
        if result.returncode != 0:
            print("  -> failed, skipping")


# 2. collect the chart files in figures/ AND its subfolders (annotations, catalogue, sample, ...)
#    figures/final is left out
all_files = [
    f for f in FIGURES.rglob("*")
    if f.suffix in (".html", ".png")
    and f.name not in SKIP_PAGES
    and f.stem not in DROPPED
    and "final" not in f.relative_to(FIGURES).parts
]

# if a chart exists as both .html and .png, keep only the .html (interactive)
html_versions = {f.with_suffix("") for f in all_files if f.suffix == ".html"}
charts = [
    f for f in all_files
    if f.suffix == ".html" or f.with_suffix("") not in html_versions
]

# order: charts in figures/ first, then each subfolder
charts.sort(key=lambda f: (len(f.relative_to(FIGURES).parts) > 1, str(f.relative_to(FIGURES))))

if not charts:
    print("No charts found in figures/. Run with --rebuild or run the chart scripts first.")
    sys.exit()


# 3. build one page: a list of links at the top, then every chart below, grouped by folder
links = ""
blocks = ""
current_folder = None
for i, chart in enumerate(charts, start=1):
    rel = chart.relative_to(FIGURES)          # e.g. sample/2_kruskal_artists.html
    folder = rel.parent.as_posix()
    folder = "main" if folder == "." else folder

    if folder != current_folder:
        current_folder = folder
        links += f'<li class="folder">{folder}</li>\n'
        blocks += f'<h1 class="folder">{folder}</h1>\n'

    title = chart.stem.replace("_", " ")
    src = rel.as_posix()
    links += f'<li><a href="#c{i}">{title}</a></li>\n'
    if chart.suffix == ".html":
        body = f'<iframe src="{src}" loading="lazy"></iframe>'
    else:
        body = f'<img src="{src}">'
    blocks += f'<section id="c{i}"><h2>{i}. {title}</h2>{body}</section>\n'

page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>All charts so far</title>
<style>
  body {{ font-family: -apple-system, Helvetica, Arial, sans-serif; max-width: 1150px;
         margin: 30px auto; padding: 0 20px; color: #222; }}
  h1 {{ margin-bottom: 4px; }}
  ul {{ columns: 2; color: #555; }}
  section {{ margin: 40px 0; border-top: 1px solid #ddd; padding-top: 10px; }}
  h2 {{ font-size: 18px; text-transform: capitalize; }}
  iframe {{ width: 100%; height: 620px; border: none; }}
  img {{ max-width: 100%; }}
  li.folder {{ font-weight: bold; color: #222; list-style: none; margin-top: 8px; }}
  h1.folder {{ margin-top: 60px; text-transform: capitalize; }}
</style></head>
<body>
<h1>All charts so far</h1>
<p>{len(charts)} charts from figures/ and its subfolders (figures/final is not included).</p>
<ul>{links}</ul>
{blocks}
</body></html>"""

OUT.write_text(page, encoding="utf-8")
print(f"Saved {OUT} with {len(charts)} charts")
webbrowser.open(OUT.resolve().as_uri())
