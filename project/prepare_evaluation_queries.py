import json
from pathlib import Path

import pandas as pd


CATALOG_PATH = Path("artifacts/catalog.parquet")
OUTPUT_PATH = Path("evaluation_queries.json")

EXPECTED_OBJECT_IDS = [
    0,
    111,
    222,
    333,
    444,
    555,
    666,
    777,
    888,
    999,
]


catalog = pd.read_parquet(CATALOG_PATH)
catalog_by_id = catalog.set_index("object_id")
catalog_descriptions = set(catalog["description"])

evaluation_queries = []

for number, object_id in enumerate(EXPECTED_OBJECT_IDS, start=1):
    if object_id not in catalog_by_id.index:
        raise ValueError(f"Object ID {object_id} is missing from the catalog")

    row = catalog_by_id.loc[object_id]
    query_text = str(row["title"])
    expected_description = str(row["description"])

    if query_text in catalog_descriptions:
        raise ValueError(
            f"Query for object {object_id} is already present "
            "among indexed descriptions"
        )

    evaluation_queries.append(
        {
            "query_id": f"query-{number:02d}",
            "query_text": query_text,
            "expected_ids": [object_id],
            "reason": (
                "The title and expected description belong to the same "
                "article pair in the pinned AG News dataset."
            ),
            "expected_description": expected_description,
        }
    )

OUTPUT_PATH.write_text(
    json.dumps(
        evaluation_queries,
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)

print(f"Prepared queries: {len(evaluation_queries)}")
print(f"Saved to: {OUTPUT_PATH}")

for item in evaluation_queries:
    print(
        f"{item['query_id']}: expected {item['expected_ids']} | "
        f"{item['query_text']}"
    )