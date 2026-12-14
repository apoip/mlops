import os

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils


MODEL_DIMENSION = 384
TOP_K = 5


class TritonPythonModel:
    def initialize(self, args):
        index_path = os.environ.get(
            "INDEX_PATH",
            "/artifacts/index.faiss",
        )

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        self.index = faiss.read_index(index_path)

        if self.index.d != MODEL_DIMENSION:
            raise ValueError(
                f"Expected index dimension {MODEL_DIMENSION}, "
                f"but received {self.index.d}"
            )

        if self.index.ntotal < TOP_K:
            raise ValueError(
                f"Index contains only {self.index.ntotal} vectors"
            )

        print(
            f"Loaded FAISS index: "
            f"{self.index.ntotal} vectors, "
            f"dimension {self.index.d}"
        )

    def execute(self, requests):
        responses = []

        for request in requests:
            try:
                input_tensor = pb_utils.get_input_tensor_by_name(
                    request,
                    "EMBEDDING",
                )

                embedding = input_tensor.as_numpy()

                if embedding.shape != (MODEL_DIMENSION,):
                    raise ValueError(
                        f"Expected EMBEDDING shape "
                        f"({MODEL_DIMENSION},), "
                        f"but received {embedding.shape}"
                    )

                query = np.ascontiguousarray(
                    embedding.reshape(1, -1),
                    dtype=np.float32,
                )

                if not np.all(np.isfinite(query)):
                    raise ValueError(
                        "EMBEDDING contains non-finite values"
                    )

                norm = np.linalg.norm(query)

                if norm == 0:
                    raise ValueError(
                        "EMBEDDING must not be a zero vector"
                    )

                query /= norm

                _, neighbor_ids = self.index.search(
                    query,
                    TOP_K,
                )

                output_tensor = pb_utils.Tensor(
                    "NEIGHBOR_IDS",
                    neighbor_ids[0].astype(np.int64),
                )

                response = pb_utils.InferenceResponse(
                    output_tensors=[output_tensor]
                )

            except Exception as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(error))
                )

            responses.append(response)

        return responses