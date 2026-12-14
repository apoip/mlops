from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "sentence-transformers/agnews"
DATASET_CONFIG = "pair"
DATASET_SPLIT = "train"
DATASET_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"

CATALOG_SIZE = 1000

OUTPUT_DIR = Path("artifacts")
CATALOG_PATH = OUTPUT_DIR / "catalog.parquet"

dataset = load_dataset(
    DATASET_NAME,
    DATASET_CONFIG,
    split=DATASET_SPLIT,
    revision=DATASET_REVISION,
    streaming=True,
)

catalog = []
seen_descriptions = set()

for source_row, item in enumerate(dataset):
    title = " ".join(item["title"].split())
    description = " ".join(item["description"].split())

    if not title or not description:
        continue

    if description in seen_descriptions:
        continue

    seen_descriptions.add(description)

    catalog.append(
        {
            "object_id": source_row,
            "title": title,
            "description": description,
        }
    )

    if len(catalog) == CATALOG_SIZE:
        break



OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

catalog_df = pd.DataFrame(catalog)
catalog_df.to_parquet(CATALOG_PATH, index=False)

print(f"Selected objects: {len(catalog)}")
print(f"Unique descriptions: {len(seen_descriptions)}")
print(f"First object: {catalog[0]}")
print(f"Catalog saved to: {CATALOG_PATH}")