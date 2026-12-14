import time
import unittest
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
NUMBER_OF_TEST_OBJECTS = 10


class SelfSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = pd.read_parquet(CATALOG_PATH)
        cls.valid_ids = set(cls.catalog["object_id"].astype(int))

        cls.model = SentenceTransformer(
            MODEL_NAME,
            revision=MODEL_REVISION,
            device="cpu",
        )
        cls.model.max_seq_length = MAX_SEQUENCE_LENGTH

        cls.client = httpclient.InferenceServerClient(url=TRITON_URL)

        deadline = time.monotonic() + 60

        while time.monotonic() < deadline:
            try:
                if (
                    cls.client.is_server_ready()
                    and cls.client.is_model_ready(TRITON_MODEL_NAME)
                ):
                    break
            except Exception:
                pass

            time.sleep(1)
        else:
            raise RuntimeError(
                "Triton server or faiss_search model did not become ready"
            )

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def search(self, embedding):
        embedding = np.asarray(embedding, dtype=np.float32)

        triton_input = httpclient.InferInput(
            "EMBEDDING",
            [EMBEDDING_DIMENSION],
            "FP32",
        )
        triton_input.set_data_from_numpy(embedding)

        requested_output = httpclient.InferRequestedOutput("NEIGHBOR_IDS")

        response = self.client.infer(
            model_name=TRITON_MODEL_NAME,
            inputs=[triton_input],
            outputs=[requested_output],
        )

        return response.as_numpy("NEIGHBOR_IDS")

    def test_ten_catalog_objects_find_themselves(self):
        row_positions = np.linspace(
            0,
            len(self.catalog) - 1,
            NUMBER_OF_TEST_OBJECTS,
            dtype=int,
        )

        selected = self.catalog.iloc[row_positions]
        descriptions = selected["description"].tolist()

        embeddings = self.model.encode(
            descriptions,
            batch_size=NUMBER_OF_TEST_OBJECTS,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        self.assertEqual(
            embeddings.shape,
            (NUMBER_OF_TEST_OBJECTS, EMBEDDING_DIMENSION),
        )

        for row, embedding in zip(
            selected.itertuples(index=False),
            embeddings,
        ):
            expected_id = int(row.object_id)
            neighbor_ids = self.search(embedding)

            with self.subTest(object_id=expected_id):
                self.assertEqual(neighbor_ids.shape, (5,))
                self.assertEqual(neighbor_ids.dtype, np.int64)

                for neighbor_id in neighbor_ids:
                    self.assertIn(int(neighbor_id), self.valid_ids)

                self.assertEqual(int(neighbor_ids[0]), expected_id)

            print(
                f"Object {expected_id}: "
                f"{neighbor_ids.tolist()} — self-search OK"
            )


if __name__ == "__main__":
    unittest.main()