import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import tritonclient.http as httpclient


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = (
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
MODEL_DIMENSION = 384
MAX_SEQUENCE_LENGTH = 256
TOP_K = 5
SERVER_START_TIMEOUT = 60

TRITON_URL = "localhost:8000"
TRITON_MODEL_NAME = "faiss_search"

CATALOG_PATH = Path("artifacts/catalog.parquet")


def parse_args():
    parser = argparse.ArgumentParser()

    query_group = parser.add_mutually_exclusive_group(
        required=True
    )

    query_group.add_argument(
        "--text",
        help="New title or other text query",
    )

    query_group.add_argument(
        "--object-id",
        type=int,
        help="Use a catalog description as a self-search query",
    )

    return parser.parse_args()


args = parse_args()

catalog = pd.read_parquet(CATALOG_PATH)
catalog_by_id = catalog.set_index("object_id")

expected_id = None

if args.object_id is not None:
    if args.object_id not in catalog_by_id.index:
        raise ValueError(
            f"Object ID {args.object_id} not found"
        )

    source_object = catalog_by_id.loc[args.object_id]
    query_text = source_object["description"]
    expected_id = args.object_id
else:
    query_text = args.text

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_NAME,
    revision=EMBEDDING_MODEL_REVISION,
    device="cpu",
)
embedding_model.max_seq_length = MAX_SEQUENCE_LENGTH

embedding = embedding_model.encode(
    query_text,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

embedding = np.asarray(
    embedding,
    dtype=np.float32,
)

if embedding.shape != (MODEL_DIMENSION,):
    raise ValueError(
        f"Expected embedding shape ({MODEL_DIMENSION},), "
        f"but received {embedding.shape}"
    )

client = httpclient.InferenceServerClient(
    url=TRITON_URL
)

deadline = time.monotonic() + SERVER_START_TIMEOUT
last_error = None

while True:
    try:
        server_ready = client.is_server_ready()
        model_ready = client.is_model_ready(
            TRITON_MODEL_NAME
        )

        if server_ready and model_ready:
            break

    except Exception as error:
        last_error = error

    if time.monotonic() >= deadline:
        raise RuntimeError(
            "Triton server or model did not become "
            f"ready within {SERVER_START_TIMEOUT} seconds"
        ) from last_error

    time.sleep(1)

    
triton_input = httpclient.InferInput(
    "EMBEDDING",
    list(embedding.shape),
    "FP32",
)
triton_input.set_data_from_numpy(embedding)

requested_output = httpclient.InferRequestedOutput(
    "NEIGHBOR_IDS"
)

response = client.infer(
    model_name=TRITON_MODEL_NAME,
    inputs=[triton_input],
    outputs=[requested_output],
)

neighbor_ids = response.as_numpy(
    "NEIGHBOR_IDS"
).reshape(-1)

if neighbor_ids.shape != (TOP_K,):
    raise ValueError(
        f"Expected {TOP_K} IDs, "
        f"but received shape {neighbor_ids.shape}"
    )

if neighbor_ids.dtype != np.int64:
    raise ValueError(
        f"Expected int64 IDs, "
        f"but received {neighbor_ids.dtype}"
    )

print(f"Query: {query_text}")
print(f"Neighbor IDs: {neighbor_ids.tolist()}")

if expected_id is not None:
    actual_first_id = int(neighbor_ids[0])

    if actual_first_id != expected_id:
        raise ValueError(
            f"Expected first ID {expected_id}, "
            f"but received {actual_first_id}"
        )

    print(
        f"Self-search check: OK, "
        f"ID {expected_id} is first"
    )

for rank, object_id in enumerate(
    neighbor_ids,
    start=1,
):
    object_id = int(object_id)

    if object_id not in catalog_by_id.index:
        raise ValueError(
            f"Triton returned unknown ID {object_id}"
        )

    article = catalog_by_id.loc[object_id]

    print()
    print(f"{rank}. Object ID: {object_id}")
    print(f"Title: {article['title']}")
    print(
        f"Description: "
        f"{article['description']}"
    )