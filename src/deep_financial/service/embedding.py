"""Turn text into vectors with the embedding model (the same model for chunks and questions)."""

import numpy as np

from deep_financial.config import get_openai, get_settings
from deep_financial.core.telemetry import record_usage

EMBED_BATCH = 256  # inputs per request, well below the API limits


def embed(texts: list[str]) -> np.ndarray:
    client, model = get_openai(), get_settings().embedding_model
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        response = client.embeddings.create(model=model, input=texts[start : start + EMBED_BATCH])
        record_usage("embed", model, response.usage)
        vectors.extend(item.embedding for item in response.data)
    return np.array(vectors, dtype="float32")
