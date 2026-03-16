import os

from openai import OpenAI

from custom_logger import get_logger_no_request
from rag.embeddings.base import BaseEmbedder

logger = get_logger_no_request(__name__)

KNOWN_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder(BaseEmbedder):
    """Embedding via OpenAI API. Requires OPENAI_API_KEY."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY env var is required for OpenAI embeddings")
        self._client = OpenAI(api_key=api_key)
        self._model = model_name
        self._dimension = KNOWN_DIMENSIONS.get(model_name, 1536)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.embeddings.create(model=self._model, input=texts)
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.exception("OpenAI embed_documents n=%d failed: %s", len(texts), e)
            raise

    def embed_query(self, text: str) -> list[float]:
        try:
            response = self._client.embeddings.create(model=self._model, input=[text])
            return response.data[0].embedding
        except Exception as e:
            logger.exception("OpenAI embed_query failed: %s", e)
            raise

    @property
    def dimension(self) -> int:
        return self._dimension
