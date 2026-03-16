from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """Provider-agnostic interface for text embedding models."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts for indexing."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query for retrieval."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this embedding model."""
        ...
