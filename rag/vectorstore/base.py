from abc import ABC, abstractmethod
from typing import Any


class BaseVectorStore(ABC):
    """Provider-agnostic interface for vector databases."""

    @abstractmethod
    def add(
        self,
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        sparse_vectors: list[tuple[list[int], list[float]]] | None = None,
    ) -> list[str]:
        """Store vectors with associated text and metadata. Returns point IDs.

        Args:
            sparse_vectors: Optional BM25 sparse vectors as ``(indices, values)``
                            tuples, one per document.  Required for hybrid search.
        """
        ...

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict]:
        """Dense-only similarity search. Returns list of {id, text, metadata, score}."""
        ...

    @abstractmethod
    def hybrid_search(
        self,
        query_vector: list[float],
        sparse_vector: tuple[list[int], list[float]],
        k: int = 5,
        prefetch_limit: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[dict]:
        """Hybrid search combining dense + sparse (BM25) with RRF fusion."""
        ...

    @abstractmethod
    def delete_by_document_id(self, document_id: int) -> int:
        """Delete all vectors belonging to a document. Returns count deleted."""
        ...
