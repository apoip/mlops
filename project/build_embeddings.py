import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_DIMENSION = 384
MAX_SEQUENCE_LENGTH = 256
BATCH_SIZE = 64

CATALOG_PATH = Path("artifacts/catalog.parquet")
EMBEDDINGS_PATH = Path("artifacts/embeddings.npy")


catalog = pd.read_parquet(CATALOG_PATH)

print(f"Catalog objects: {len(catalog)}")
print(f"Loading model: {MODEL_NAME}")

model = SentenceTransformer(
    MODEL_NAME,
    revision=MODEL_REVISION,
    device="cpu",
)
model.max_seq_length = MAX_SEQUENCE_LENGTH

actual_dimension = model.get_embedding_dimension()

if actual_dimension != MODEL_DIMENSION:
    raise ValueError(
        f"Expected dimension {MODEL_DIMENSION}, "
        f"but model returned {actual_dimension}"
    )

started_at = time.perf_counter()

embeddings = model.encode(
    catalog["description"].tolist(),
    batch_size=BATCH_SIZE,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True,
)

elapsed_seconds = time.perf_counter() - started_at

embeddings = np.asarray(embeddings, dtype=np.float32)

expected_shape = (len(catalog), MODEL_DIMENSION)

if embeddings.shape != expected_shape:
    raise ValueError(
        f"Expected shape {expected_shape}, "
        f"but received {embeddings.shape}"
    )

norms = np.linalg.norm(embeddings, axis=1)

if not np.allclose(norms, 1.0, atol=1e-5):
    raise ValueError("Embeddings are not L2-normalized")

EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
np.save(EMBEDDINGS_PATH, embeddings)

print(f"Embeddings shape: {embeddings.shape}")
print(f"Embeddings dtype: {embeddings.dtype}")
print(f"First vector norm: {norms[0]:.6f}")
print(f"Encoding time: {elapsed_seconds:.2f} seconds")
print(f"Embeddings saved to: {EMBEDDINGS_PATH}")