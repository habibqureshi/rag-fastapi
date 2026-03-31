import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseVector,
    PointStruct,
    Filter,
    FilterSelector,
    FieldCondition,
    MatchValue,
    Prefetch,
    FusionQuery,
    Fusion,
)

from custom_logger import get_logger_no_request
from rag.vectorstore.base import BaseVectorStore

logger = get_logger_no_request(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


class QdrantVectorStore(BaseVectorStore):
    """Qdrant-backed vector store with hybrid (dense + sparse) support.

    Collections are created with **named** vectors so that both a dense
    embedding and a BM25 sparse representation live on the same point.
    """

    def __init__(
        self,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        collection_name: str = "rag_documents_openai",
        vector_dimension: int = 1024,
    ):
        self._client = QdrantClient(url=url, api_key=api_key)
        self._collection = collection_name
        self._dimension = vector_dimension
        self._ensure_collection()

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def _ensure_collection(self):
        try:
            existing = [c.name for c in self._client.get_collections().collections]
            if self._collection not in existing:
                self._create_hybrid_collection()
                return

            info = self._client.get_collection(self._collection)
            vectors_cfg = info.config.params.vectors
            is_named = isinstance(vectors_cfg, dict) and DENSE_VECTOR_NAME in vectors_cfg
            if not is_named:
                logger.warning(
                    "Collection '%s' uses legacy unnamed vectors — recreating "
                    "with hybrid (dense+sparse) support.  Existing data will be lost.",
                    self._collection,
                )
                self._client.delete_collection(self._collection)
                self._create_hybrid_collection()
        except Exception as e:
            logger.exception("Qdrant _ensure_collection failed: %s", e)
            raise

    def _create_hybrid_collection(self):
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=self._dimension,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(),
            },
        )
        logger.info(
            "Qdrant created collection '%s' dim=%d (hybrid: dense + bm25-sparse)",
            self._collection,
            self._dimension,
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(
        self,
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        sparse_vectors: list[tuple[list[int], list[float]]] | None = None,
    ) -> list[str]:
        try:
            ids = [str(uuid.uuid4()) for _ in vectors]
            points: list[PointStruct] = []

            for i, (point_id, dense_vec, doc, meta) in enumerate(
                zip(ids, vectors, documents, metadatas)
            ):
                vec_payload: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vec}

                if sparse_vectors and i < len(sparse_vectors):
                    indices, values = sparse_vectors[i]
                    if indices:
                        vec_payload[SPARSE_VECTOR_NAME] = SparseVector(
                            indices=indices, values=values,
                        )

                points.append(
                    PointStruct(id=point_id, vector=vec_payload, payload={"text": doc, **meta})
                )

            self._client.upsert(collection_name=self._collection, points=points)
            logger.info("Qdrant upserted %d points (hybrid) to '%s'", len(points), self._collection)
            return ids
        except Exception as e:
            logger.exception("Qdrant add failed n=%d: %s", len(vectors), e)
            raise

    # ------------------------------------------------------------------
    # Dense-only search (backward-compatible)
    # ------------------------------------------------------------------

    def search(
        self,
        query_vector: list[float],
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict]:
        try:
            qdrant_filter = self._build_filter(filters) if filters else None
            logger.info("Qdrant dense search qdrant_filter=%s", qdrant_filter)
            response = self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=qdrant_filter,
                limit=k,
            )
            out = self._hits_to_dicts(response.points)
            logger.info("Qdrant dense search k=%d returned %d hits", k, len(out))
            return out
        except Exception as e:
            logger.exception("Qdrant search failed: %s", e)
            raise

    # ------------------------------------------------------------------
    # Hybrid search (dense + BM25 sparse → RRF)
    # ------------------------------------------------------------------

    def hybrid_search(
        self,
        query_vector: list[float],
        sparse_vector: tuple[list[int], list[float]],
        k: int = 5,
        prefetch_limit: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> list[dict]:
        try:
            qdrant_filter = self._build_filter(filters) if filters else None

            prefetch_list: list[Prefetch] = [
                Prefetch(
                    query=query_vector,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_limit,
                    filter=qdrant_filter,
                ),
            ]

            indices, values = sparse_vector
            if indices:
                prefetch_list.append(
                    Prefetch(
                        query=SparseVector(indices=indices, values=values),
                        using=SPARSE_VECTOR_NAME,
                        limit=prefetch_limit,
                        filter=qdrant_filter,
                    ),
                )

            response = self._client.query_points(
                collection_name=self._collection,
                prefetch=prefetch_list,
                query=FusionQuery(fusion=Fusion.RRF),
                limit=k,
            )
            out = self._hits_to_dicts(response.points)
            logger.info("Qdrant hybrid search k=%d returned %d hits", k, len(out))
            return out
        except Exception as e:
            logger.exception("Qdrant hybrid_search failed: %s", e)
            raise

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_document_id(self, document_id: int) -> int:
        try:
            self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="document_id",
                                match=MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
            )
            logger.info("Qdrant delete_by_document_id doc_id=%d", document_id)
            return 0
        except Exception as e:
            logger.exception("Qdrant delete_by_document_id doc_id=%d failed: %s", document_id, e)
            raise

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _hits_to_dicts(hits) -> list[dict]:
        return [
            {
                "id": str(h.id),
                "text": h.payload.get("text", ""),
                "metadata": {k: v for k, v in h.payload.items() if k != "text"},
                "score": h.score,
            }
            for h in hits
        ]

    @staticmethod
    def _build_filter(filters: dict[str, Any]) -> Filter | None:
        conditions = [
            FieldCondition(key=key, match=MatchValue(value=value))
            for key, value in filters.items()
            if value is not None
        ]
        return Filter(must=conditions) if conditions else None
