import os

from google import genai

from custom_logger import get_logger_no_request
from rag.embeddings.base import BaseEmbedder

logger = get_logger_no_request(__name__)

KNOWN_DIMENSIONS = {
    "gemini-embedding-exp-03-07": 3072,
    "text-embedding-004": 768,
}


class GeminiEmbedder(BaseEmbedder):
    """Embedding via Google Gemini API. Requires GEMINI_API_KEY."""

    def __init__(self, model_name: str = "gemini-embedding-exp-03-07"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY env var is required for Gemini embeddings")
        self._client = genai.Client(api_key=api_key)
        self._model = model_name
        self._dimension = KNOWN_DIMENSIONS.get(model_name, 3072)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            result = self._client.models.embed_content(
                model=self._model,
                contents=texts,
            )
            return [e.values for e in result.embeddings]
        except Exception as e:
            logger.exception("Gemini embed_documents n=%d failed: %s", len(texts), e)
            raise

    def embed_query(self, text: str) -> list[float]:
        try:
            result = self._client.models.embed_content(
                model=self._model,
                contents=[text],
            )
            return result.embeddings[0].values
        except Exception as e:
            logger.exception("Gemini embed_query failed: %s", e)
            raise

    @property
    def dimension(self) -> int:
        return self._dimension
