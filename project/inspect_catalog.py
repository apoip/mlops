from pathlib import Path

import pandas as pd


CATALOG_PATH = Path("artifacts/catalog.parquet")

catalog = pd.read_parquet(CATALOG_PATH)

print(f"Rows: {len(catalog)}")
print(f"Columns: {list(catalog.columns)}")
print(f"Unique IDs: {catalog['object_id'].nunique()}")
print(f"Unique descriptions: {catalog['description'].nunique()}")
print()
print(catalog.dtypes)

object_id = 0
matching_rows = catalog[catalog["object_id"] == object_id]

if matching_rows.empty:
    raise ValueError(f"Object ID {object_id} not found")

article = matching_rows.iloc[0]

print()
print(f"Object ID: {article['object_id']}")
print(f"Title: {article['title']}")
print(f"Description: {article['description']}")