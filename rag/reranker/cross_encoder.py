from sentence_transformers import CrossEncoder

from custom_logger import get_logger_no_request
from rag.reranker.base import BaseReranker

logger = get_logger_no_request(__name__)


class CrossEncoderReranker(BaseReranker):
    """Reranker backed by a sentence-transformers ``CrossEncoder`` model.

    Default model: ``cross-encoder/ms-marco-MiniLM-L-6-v2`` — fast, English,
    trained on MS-MARCO passage ranking.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info("Loading CrossEncoder reranker: %s", model_name)
        self._model = CrossEncoder(model_name)
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        if not chunks:
            return []

        try:
            pairs = [(query, chunk["text"]) for chunk in chunks]
            scores = self._model.predict(pairs)

            for chunk, score in zip(chunks, scores):
                chunk["rerank_score"] = float(score)

            reranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
            logger.info(
                "Reranked %d chunks → top %d (model=%s)",
                len(chunks), min(top_k, len(reranked)), self._model_name,
            )
            return reranked[:top_k]
        except Exception as e:
            logger.exception("Reranking failed, returning original order: %s", e)
            return chunks[:top_k]
