# %% [markdown]
# # 03 - The Genius annotations: how many, and how many are unreviewed
#
#   1. Share reviewed / pending by release period
#   2. Annotations per release year, reviewed and pending
#
# Run from the project root:
#     python notebooks/03_explore_annotations.py
# Figures go to figures/annotations/.

# %%
import sys

import pandas as pd

sys.path.insert(0, "src")
from visualization import annotation_charts as ac
from visualization.charts import save

ann = pd.read_csv("data/raw/annotations.csv")
ann = ann[ann.word_count > 0]                 # 8 annotations have no text
print(f"{len(ann):,} annotations on {ann.song_id.nunique()} songs")

# %% 1. Share of unreviewed annotations, by period
save(ac.status_by_period(ann), "1_status_by_period", "annotations")

# %% 2. Annotations per year, reviewed and pending
save(ac.annotations_by_year(ann), "2_annotations_by_year", "annotations")
