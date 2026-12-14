import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tritonclient.http as httpclient
from sentence_transformers import SentenceTransformer


TRITON_URL = "localhost:8000"
TRITON_MODEL_NAME = "faiss_search"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_SEQUENCE_LENGTH = 256
EMBEDDING_DIMENSION = 384

CATALOG_PATH = Path("artifacts/catalog.parquet")
QUERIES_PATH = Path("evaluation_queries.json")


def wait_for_triton(client, timeout_seconds=60):
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        try:
            if (
                client.is_server_ready()
                and client.is_model_ready(TRITON_MODEL_NAME)
            ):
                return
        except Exception:
            pass

        time.sleep(1)

    raise RuntimeError(
        "Triton server or faiss_search model did not become ready"
    )


def search(client, embedding):
    embedding = np.asarray(embedding, dtype=np.float32)

    if embedding.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(
            f"Expected embedding shape ({EMBEDDING_DIMENSION},), "
            f"got {embedding.shape}"
        )

    triton_input = httpclient.InferInput(
        "EMBEDDING",
        [EMBEDDING_DIMENSION],
        "FP32",
    )
    triton_input.set_data_from_numpy(embedding)

    requested_output = httpclient.InferRequestedOutput("NEIGHBOR_IDS")

    response = client.infer(
        model_name=TRITON_MODEL_NAME,
        inputs=[triton_input],
        outputs=[requested_output],
    )

    neighbor_ids = response.as_numpy("NEIGHBOR_IDS")

    if neighbor_ids.shape != (5,):
        raise RuntimeError(
            f"Expected five neighbor IDs, got {neighbor_ids.shape}"
        )

    return neighbor_ids.astype(np.int64)


catalog = pd.read_parquet(CATALOG_PATH)
catalog_by_id = catalog.set_index("object_id")

evaluation_queries = json.loads(
    QUERIES_PATH.read_text(encoding="utf-8")
)

model = SentenceTransformer(
    MODEL_NAME,
    revision=MODEL_REVISION,
    device="cpu",
)
model.max_seq_length = MAX_SEQUENCE_LENGTH

query_texts = [item["query_text"] for item in evaluation_queries]

query_embeddings = model.encode(
    query_texts,
    batch_size=len(query_texts),
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=False,
).astype(np.float32)

client = httpclient.InferenceServerClient(url=TRITON_URL)
wait_for_triton(client)

results = []
hit_count = 0

for item, embedding in zip(evaluation_queries, query_embeddings):
    neighbor_ids = search(client, embedding)
    expected_ids = {int(value) for value in item["expected_ids"]}
    returned_ids = [int(value) for value in neighbor_ids]

    matching_ids = expected_ids.intersection(returned_ids)
    hit = bool(matching_ids)

    if hit:
        hit_count += 1

    results.append(
        {
            "query_id": item["query_id"],
            "query_text": item["query_text"],
            "expected_ids": sorted(expected_ids),
            "neighbor_ids": returned_ids,
            "hit": hit,
        }
    )

    status = "HIT" if hit else "MISS"

    print(f"\n{item['query_id']} — {status}")
    print(f"Query: {item['query_text']}")
    print(f"Expected IDs: {sorted(expected_ids)}")
    print(f"Neighbor IDs: {returned_ids}")

hit_at_5 = hit_count / len(evaluation_queries)

print("\n" + "=" * 70)
print(f"Queries: {len(evaluation_queries)}")
print(f"Hits: {hit_count}")
print(f"Hit@5: {hit_count}/{len(evaluation_queries)} = {hit_at_5:.3f}")

misses = [result for result in results if not result["hit"]]
example = misses[0] if misses else results[0]

print("\nDetailed answer analysis")
print("=" * 70)
print(f"Query: {example['query_text']}")
print(f"Expected IDs: {example['expected_ids']}")
print(f"Result: {'HIT' if example['hit'] else 'MISS'}")

for rank, object_id in enumerate(example["neighbor_ids"], start=1):
    row = catalog_by_id.loc[object_id]

    print(f"\n{rank}. Object ID: {object_id}")
    print(f"Title: {row['title']}")
    print(f"Description: {row['description']}")

client.close()