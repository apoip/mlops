import argparse
import json
import time
from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_NAME = "sentence-transformers/agnews"
DATASET_CONFIG = "pair"
DATASET_SPLIT = "train"
DATASET_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"

DEFAULT_CATALOG_SIZE = 100_000

OUTPUT_DIR = Path("artifacts")
CATALOG_PATH = OUTPUT_DIR / "catalog.parquet"
METADATA_PATH = OUTPUT_DIR / "catalog_metadata.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a deterministic AG News catalog"
    )
    parser.add_argument(
        "--catalog-size",
        type=int,
        default=DEFAULT_CATALOG_SIZE,
        help="Number of unique article descriptions to select",
    )
    return parser.parse_args()


def normalize_text(text):
    return " ".join(str(text).split())


def main():
    args = parse_args()

    if args.catalog_size <= 0:
        raise ValueError("Catalog size must be positive")

    started_at = time.monotonic()

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        streaming=False,
    )

    catalog = []
    seen_descriptions = set()

    for source_row, item in enumerate(dataset):
        title = normalize_text(item["title"])
        description = normalize_text(item["description"])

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

        if len(catalog) % 10_000 == 0:
            print(f"Selected {len(catalog):,} unique objects")

        if len(catalog) == args.catalog_size:
            break

    if len(catalog) != args.catalog_size:
        raise RuntimeError(
            f"Requested {args.catalog_size} objects, "
            f"but selected only {len(catalog)}"
        )

    catalog_frame = pd.DataFrame(catalog)

    if not catalog_frame["object_id"].is_unique:
        raise RuntimeError("Object IDs are not unique")

    if not catalog_frame["description"].is_unique:
        raise RuntimeError("Descriptions are not unique")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog_frame.to_parquet(CATALOG_PATH, index=False)

    metadata = {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "dataset_split": DATASET_SPLIT,
        "dataset_revision": DATASET_REVISION,
        "selection_rule": (
            "Read the pinned train split in source order, normalize "
            "whitespace, remove empty rows and duplicate descriptions, "
            "then take the first requested number of unique descriptions. "
            "The permanent object ID is the original source row number."
        ),
        "catalog_size": len(catalog_frame),
        "unique_ids": int(catalog_frame["object_id"].nunique()),
        "unique_descriptions": int(
            catalog_frame["description"].nunique()
        ),
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    elapsed_seconds = time.monotonic() - started_at

    print(f"Selected objects: {len(catalog_frame)}")
    print(
        "Unique descriptions: "
        f"{catalog_frame['description'].nunique()}"
    )
    print(
        f"Unique IDs: {catalog_frame['object_id'].nunique()}"
    )
    print(f"First object: {catalog_frame.iloc[0].to_dict()}")
    print(f"Catalog saved to: {CATALOG_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")
    print(f"Preparation time: {elapsed_seconds:.2f} seconds")


if __name__ == "__main__":
    main()