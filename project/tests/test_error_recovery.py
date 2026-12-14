import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException


TRITON_URL = "localhost:8000"
MODEL_NAME = "faiss_search"
EMBEDDING_DIMENSION = 384

CATALOG_PATH = Path("artifacts/catalog.parquet")
EMBEDDINGS_PATH = Path("artifacts/embeddings.npy")


class TritonErrorRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = httpclient.InferenceServerClient(url=TRITON_URL)

        deadline = time.monotonic() + 60

        while time.monotonic() < deadline:
            try:
                if (
                    cls.client.is_server_ready()
                    and cls.client.is_model_ready(MODEL_NAME)
                ):
                    return
            except Exception:
                pass

            time.sleep(1)

        raise RuntimeError(
            "Triton server or faiss_search model did not become ready"
        )

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def infer(self, vector):
        vector = np.asarray(vector, dtype=np.float32)

        triton_input = httpclient.InferInput(
            "EMBEDDING",
            list(vector.shape),
            "FP32",
        )
        triton_input.set_data_from_numpy(vector)

        requested_output = httpclient.InferRequestedOutput("NEIGHBOR_IDS")

        response = self.client.infer(
            model_name=MODEL_NAME,
            inputs=[triton_input],
            outputs=[requested_output],
        )

        return response.as_numpy("NEIGHBOR_IDS")

    def test_invalid_dimension_then_valid_request(self):
        invalid_vector = np.zeros(
            EMBEDDING_DIMENSION - 1,
            dtype=np.float32,
        )

        with self.assertRaises(InferenceServerException):
            self.infer(invalid_vector)

        catalog = pd.read_parquet(CATALOG_PATH)
        embeddings = np.load(EMBEDDINGS_PATH)

        expected_id = int(catalog.iloc[0]["object_id"])
        neighbor_ids = self.infer(embeddings[0])

        self.assertEqual(neighbor_ids.shape, (5,))
        self.assertEqual(neighbor_ids.dtype, np.int64)
        self.assertEqual(int(neighbor_ids[0]), expected_id)

        print(
            "Invalid vector rejected; "
            f"next valid request returned {neighbor_ids.tolist()}"
        )


if __name__ == "__main__":
    unittest.main()