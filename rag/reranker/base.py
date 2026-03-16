from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """Provider-agnostic interface for cross-encoder rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Score each chunk against *query* jointly and return the top-k."""
        ...
