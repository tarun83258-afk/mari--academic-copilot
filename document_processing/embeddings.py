"""
Embedding provider for converting extracted PDF text chunks into vectors.

Uses ChromaDB's local ONNX MiniLM-L6-v2 sentence-transformer model so
embeddings are deterministic, fast, and free of API rate limits.
"""

from functools import lru_cache

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


@lru_cache(maxsize=1)
def get_embedding_function() -> DefaultEmbeddingFunction:
    """Return a cached local sentence-transformer embedding function."""
    return DefaultEmbeddingFunction()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate vector embeddings for a list of text strings."""
    if not texts:
        return []
    ef = get_embedding_function()
    vectors = ef(texts)
    return [[float(x) for x in vec] for vec in vectors]
