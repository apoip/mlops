import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


MODEL_DIMENSION = 384
TOP_K = 5

CATALOG_PATH = Path("artifacts/catalog.parquet")
EMBEDDINGS_PATH = Path("artifacts/embeddings.npy")
INDEX_PATH = Path("artifacts/index.faiss")


catalog = pd.read_parquet(CATALOG_PATH)
embeddings = np.load(EMBEDDINGS_PATH)

object_ids = catalog["object_id"].to_numpy(dtype=np.int64)

expected_shape = (len(catalog), MODEL_DIMENSION)

if embeddings.shape != expected_shape:
    raise ValueError(
        f"Expected embeddings shape {expected_shape}, "
        f"but received {embeddings.shape}"
    )

if len(np.unique(object_ids)) != len(object_ids):
    raise ValueError("Object IDs are not unique")

norms = np.linalg.norm(embeddings, axis=1)

if not np.allclose(norms, 1.0, atol=1e-5):
    raise ValueError("Embeddings are not L2-normalized")

embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
object_ids = np.ascontiguousarray(object_ids, dtype=np.int64)

base_index = faiss.IndexFlatIP(MODEL_DIMENSION)
index = faiss.IndexIDMap2(base_index)

started_at = time.perf_counter()
index.add_with_ids(embeddings, object_ids)
build_seconds = time.perf_counter() - started_at

if index.ntotal != len(catalog):
    raise ValueError(
        f"Index contains {index.ntotal} vectors, "
        f"but catalog contains {len(catalog)} objects"
    )

INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
faiss.write_index(index, str(INDEX_PATH))

scores, neighbor_ids = index.search(embeddings[0:1], TOP_K)

expected_first_id = int(object_ids[0])
actual_first_id = int(neighbor_ids[0][0])

if actual_first_id != expected_first_id:
    raise ValueError(
        f"Expected first ID {expected_first_id}, "
        f"but received {actual_first_id}"
    )

print(f"Index vectors: {index.ntotal}")
print(f"Vector dimension: {index.d}")
print(f"Unique IDs: {len(np.unique(object_ids))}")
print("Metric: cosine similarity via normalized inner product")
print(f"Build time: {build_seconds:.6f} seconds")
print(f"Index size: {INDEX_PATH.stat().st_size} bytes")
print(f"Test query ID: {expected_first_id}")
print(f"Neighbor IDs: {neighbor_ids[0].tolist()}")
print(f"Similarity scores: {scores[0].tolist()}")
print(f"Index saved to: {INDEX_PATH}")