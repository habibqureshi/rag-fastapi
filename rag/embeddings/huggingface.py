from sentence_transformers import SentenceTransformer

from custom_logger import get_logger_no_request
from rag.embeddings.base import BaseEmbedder

logger = get_logger_no_request(__name__)


class HuggingFaceEmbedder(BaseEmbedder):
    """Embedding via any sentence-transformers model (runs locally, no API key)."""

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self._model = SentenceTransformer(model_name)
        self._dimension: int = self._model.get_sentence_embedding_dimension()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            embeddings = self._model.encode(texts, normalize_embeddings=True)
            return embeddings.tolist()
        except Exception as e:
            logger.exception("HuggingFace embed_documents n=%d failed: %s", len(texts), e)
            raise

    def embed_query(self, text: str) -> list[float]:
        try:
            embedding = self._model.encode(text, normalize_embeddings=True)
            return embedding.tolist()
        except Exception as e:
            logger.exception("HuggingFace embed_query failed: %s", e)
            raise

    @property
    def dimension(self) -> int:
        return self._dimension
