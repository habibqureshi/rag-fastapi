"""
RAG retriever — the glue between vector search and LLM generation.

Pipeline stages (each optional):
  1. Query Expansion   → generate alternative phrasings via LLM
  2. Hybrid Search     → dense + BM25 sparse with RRF fusion  (per query)
  3. Deduplication     → merge results across expanded queries
  4. Reranking         → cross-encoder rescoring
  5. LLM Generation    → answer from final context
"""

from typing import Any

from custom_logger import get_logger_no_request
from rag.config import get_embedder, get_llm, get_reranker, get_vector_store
from rag.embeddings.base import BaseEmbedder
from rag.indexing.sparse import build_sparse_vector
from rag.llm.base import BaseLLM
from rag.reranker.base import BaseReranker
from rag.retriever.query_expansion import expand_query
from rag.vectorstore.base import BaseVectorStore

logger = get_logger_no_request(__name__)

RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions based on the provided context.\n"
    "Use ONLY the information from the context below to answer. "
    "If the context does not contain enough information, say so clearly.\n"
    "Do not make up information. Cite relevant parts of the context when possible."
)


# ------------------------------------------------------------------
# Low-level: single-query retrieval
# ------------------------------------------------------------------

def retrieve(
    query: str,
    k: int = 5,
    category: str | None = None,
    title: str | None = None,
    source: str | None = None,
    document_id: int | None = None,
    split_mode: str | None = None,
    embedder: BaseEmbedder | None = None,
    store: BaseVectorStore | None = None,
    use_hybrid: bool = True,
    prefetch_limit: int = 50,
) -> list[dict]:
    """Embed *query* and run either hybrid or dense-only search."""
    try:
        logger.info("retrieve start query=%s k=%d hybrid=%s", query[:80], k, use_hybrid)
        _embedder = embedder or get_embedder()
        _store = store or get_vector_store()
        query_vector = _embedder.embed_query(query)

        filters: dict[str, Any] = {}
        if category:
            filters["category"] = category
        if title:
            filters["title"] = title
        if source:
            filters["source"] = source
        if document_id:
            filters["document_id"] = document_id
        if split_mode:
            filters["split_mode"] = split_mode
        flt = filters or None
        logger.info("retrieve filters=%s", filters)
       
        if use_hybrid:
            sparse = build_sparse_vector(query)
            results = _store.hybrid_search(
                query_vector=query_vector,
                sparse_vector=sparse,
                k=k,
                prefetch_limit=prefetch_limit,
                filters=flt,
            )
        else:
            results = _store.search(query_vector=query_vector, k=k, filters=flt)

        logger.info("retrieve done hits=%d", len(results))
        return results
    except Exception as e:
        logger.exception("retrieve failed: %s", e)
        raise


# ------------------------------------------------------------------
# Mid-level: expansion + retrieval + dedup
# ------------------------------------------------------------------

def retrieve_with_expansion(
    query: str,
    k: int = 5,
    n_expansions: int = 3,
    llm: BaseLLM | None = None,
    **search_kwargs,
) -> list[dict]:
    """Run *query* + LLM-expanded variants through ``retrieve``, then dedup."""
    try:
        _llm = llm or get_llm()
        expansions = expand_query(query, _llm, n=n_expansions)
        all_queries = [query] + expansions
        logger.info("retrieve_with_expansion %d total queries", len(all_queries))

        seen_ids: set[str] = set()
        merged: list[dict] = []

        for q in all_queries:
            hits = retrieve(query=q, k=k, **search_kwargs)
            for h in hits:
                if h["id"] not in seen_ids:
                    seen_ids.add(h["id"])
                    merged.append(h)

        logger.info("retrieve_with_expansion deduped to %d chunks", len(merged))
        return merged
    except Exception as e:
        logger.exception("retrieve_with_expansion failed: %s", e)
        raise


# ------------------------------------------------------------------
# Mid-level: reranking
# ------------------------------------------------------------------

def rerank_results(
    query: str,
    chunks: list[dict],
    top_k: int = 5,
    reranker: BaseReranker | None = None,
) -> list[dict]:
    """Score *chunks* against *query* with a cross-encoder and return top-k."""
    _reranker = reranker or get_reranker()
    return _reranker.rerank(query, chunks, top_k)


# ------------------------------------------------------------------
# Full RAG pipeline
# ------------------------------------------------------------------

def query_with_llm(
    query: str,
    k: int = 5,
    category: str | None = None,
    title: str | None = None,
    source: str | None = None,
    document_id: int | None = None,
    split_mode: str | None = None,
    embedder: BaseEmbedder | None = None,
    store: BaseVectorStore | None = None,
    llm: BaseLLM | None = None,
    reranker: BaseReranker | None = None,
    use_hybrid: bool = True,
    use_reranking: bool = True,
    use_query_expansion: bool = False,
    n_expansions: int = 3,
    prefetch_limit: int = 50,
) -> dict[str, Any]:
    """Full RAG pipeline: [expand →] hybrid retrieve [→ rerank] → LLM answer."""
    try:
        logger.info(
            "query_with_llm start query=%s k=%d hybrid=%s rerank=%s expand=%s",
            query[:80], k, use_hybrid, use_reranking, use_query_expansion,
        )

        
        search_kwargs: dict[str, Any] = {}
        if category:
            search_kwargs["category"] = category
        if title:
            search_kwargs["title"] = title
        if source:
            search_kwargs["source"] = source
        if document_id is not None:
            search_kwargs["document_id"] = document_id
        if split_mode:
            search_kwargs["split_mode"] = split_mode
        if embedder:
            search_kwargs["embedder"] = embedder
        if store:
            search_kwargs["store"] = store
        if use_hybrid is not None:
            search_kwargs["use_hybrid"] = use_hybrid
        if use_reranking:
            search_kwargs["use_reranking"] = use_reranking
        if n_expansions:
            search_kwargs["n_expansions"] = n_expansions
        if prefetch_limit:
            search_kwargs["prefetch_limit"] = prefetch_limit

        fetch_k = prefetch_limit if use_reranking else k

        logger.info("query_with_llm search_kwargs=%s", search_kwargs)

        if use_query_expansion:
            chunks = retrieve_with_expansion(
                query=query, k=fetch_k, n_expansions=n_expansions,
                llm=llm, **search_kwargs,
            )
        else:
            chunks = retrieve(query=query, k=fetch_k, **search_kwargs)

        if use_reranking and chunks:
            chunks = rerank_results(query, chunks, top_k=k, reranker=reranker)
        else:
            chunks = chunks[:k]

        if not chunks:
            logger.info("query_with_llm no chunks found")
            return {"answer": "No relevant context found for your query.", "sources": []}

        context_parts = [f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1)]
        context_text = "\n\n".join(context_parts)
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

        _llm = llm or get_llm()
        answer = _llm.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=user_prompt)

        sources = [
            {
                "text": c["text"],
                "metadata": c["metadata"],
                "score": c.get("rerank_score", c["score"]),
            }
            for c in chunks
        ]
        logger.info("query_with_llm done")
        return {"answer": answer, "sources": sources}
    except Exception as e:
        logger.exception("query_with_llm failed: %s", e)
        raise
