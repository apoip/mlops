from datasets import load_dataset


DATASET_NAME = "sentence-transformers/agnews"
DATASET_CONFIG = "pair"
DATASET_SPLIT = "train"
DATASET_REVISION = "e8a1e3d19a3c0c6da937ceaebc94a120b5003b9d"

dataset = load_dataset(
    DATASET_NAME,
    DATASET_CONFIG,
    split=DATASET_SPLIT,
    revision=DATASET_REVISION,
    streaming=True,
)

first_item = next(iter(dataset))
print(first_item)
