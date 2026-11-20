import pandas as pd
from pathlib import Path

full = Path("data/raw/annotations.csv")
cleaned = Path("data/raw/annotations_clean.csv")
print(len(pd.read_csv(full)) - len(pd.read_csv(cleaned)))

      
