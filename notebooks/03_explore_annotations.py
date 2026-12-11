import sys
import pandas as pd

sys.path.insert(0, "src")
from visualization import annotation_charts as ac
from visualization.charts import save

ann = pd.read_csv("data/raw/annotations.csv")
ann = ann[ann.word_count > 0]                 
print(f"{len(ann):,} annotations on {ann.song_id.nunique()} songs")
save(ac.status_by_period(ann), "1_status_by_period", "annotations")
save(ac.annotations_by_year(ann), "2_annotations_by_year", "annotations")
