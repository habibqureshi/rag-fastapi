"""
Text chunking using LangChain RecursiveCharacterTextSplitter.

Sensible defaults for RAG: 800-char chunks with 200-char overlap,
split hierarchy of paragraph -> line -> sentence -> word -> char.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 100
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: list[str] | None = None,
) -> list[Document]:
    """Split LangChain Documents into chunks suitable for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or DEFAULT_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(documents)


# ---------------------------------------------------------------------------
# Semantic splitting -- groups sentences by embedding similarity
# ---------------------------------------------------------------------------

import math
import re
from typing import TYPE_CHECKING

from custom_logger import get_logger_no_request

if TYPE_CHECKING:
    from rag.embeddings.base import BaseEmbedder

logger = get_logger_no_request(__name__)

# Tunable defaults
SEMANTIC_MAX_CHUNK_CHARS = 1200
SEMANTIC_MIN_CHUNK_CHARS = 200
SEMANTIC_SIMILARITY_THRESHOLD = 0.4
SEMANTIC_OVERLAP_SENTENCES = 1
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors (pure-python, no numpy needed)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentence-level segments.
    Uses punctuation boundaries (.!?) and double-newlines.
    Strips empty / whitespace-only results.
    """
    parts = _SENTENCE_RE.split(text)
    return [s.strip() for s in parts if s.strip()]


def _validate_params(
    embedder: "BaseEmbedder",
    max_chunk_chars: int,
    min_chunk_chars: int,
    similarity_threshold: float,
    overlap_sentences: int,
) -> None:
    """Raise ValueError for clearly wrong parameters so callers get a fast, clear error."""
    if embedder is None:
        raise ValueError("semantic_split_documents requires an embedder instance")
    if max_chunk_chars < 1:
        raise ValueError(f"max_chunk_chars must be >= 1, got {max_chunk_chars}")
    if min_chunk_chars < 0:
        raise ValueError(f"min_chunk_chars must be >= 0, got {min_chunk_chars}")
    if min_chunk_chars >= max_chunk_chars:
        raise ValueError(
            f"min_chunk_chars ({min_chunk_chars}) must be < max_chunk_chars ({max_chunk_chars})"
        )
    if not (0.0 <= similarity_threshold <= 1.0):
        raise ValueError(f"similarity_threshold must be in [0, 1], got {similarity_threshold}")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must be >= 0, got {overlap_sentences}")


def _build_chunks_from_groups(
    sentence_groups: list[list[str]],
    overlap_sentences: int,
) -> list[str]:
    """Join sentence groups into chunk strings, adding overlap sentences from
    the previous group to preserve cross-boundary context."""
    chunks: list[str] = []
    for idx, group in enumerate(sentence_groups):
        if overlap_sentences > 0 and idx > 0:
            prev = sentence_groups[idx - 1]
            overlap = prev[-overlap_sentences:]
            text = " ".join(overlap + group)
        else:
            text = " ".join(group)
        chunks.append(text)
    return chunks


def semantic_split_documents(
    documents: list[Document],
    embedder: "BaseEmbedder",
    *,
    max_chunk_chars: int = SEMANTIC_MAX_CHUNK_CHARS,
    min_chunk_chars: int = SEMANTIC_MIN_CHUNK_CHARS,
    similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD,
    overlap_sentences: int = SEMANTIC_OVERLAP_SENTENCES,
) -> list[Document]:
    """Split LangChain Documents into semantically coherent chunks.

    Algorithm
    ---------
    1. Split each document's text into sentences.
    2. Embed every sentence with the provided *embedder*.
    3. Walk sentences in order; while the running chunk is below
       *max_chunk_chars* **and** consecutive sentence similarity ≥
       *similarity_threshold*, keep appending to the current chunk.
    4. When similarity drops below the threshold (semantic break) **or**
       the chunk would exceed *max_chunk_chars*, start a new chunk.
    5. Tiny trailing chunks (< *min_chunk_chars*) are merged back into
       the previous chunk so we don't create near-empty fragments.
    6. Optionally prepend *overlap_sentences* from the previous chunk to
       the next chunk (similar to character overlap in recursive splitting).

    Parameters
    ----------
    documents : list[Document]
        LangChain Documents (typically one per ingested file / text block).
    embedder : BaseEmbedder
        Any provider that implements ``embed_documents``.
    max_chunk_chars : int
        Hard upper-bound for chunk length in characters.
    min_chunk_chars : int
        Chunks shorter than this are merged into the previous chunk.
    similarity_threshold : float
        Cosine-similarity cutoff (0-1).  Lower = fewer, larger chunks.
    overlap_sentences : int
        Number of trailing sentences from the previous chunk to prepend
        to the next chunk for cross-boundary context.

    Returns
    -------
    list[Document]
        New Document objects whose ``page_content`` is a semantic chunk
        and whose ``metadata`` is copied from the parent document with
        an added ``chunk_index`` key.

    Raises
    ------
    ValueError
        If parameters are invalid (e.g. no embedder, bad thresholds).
    RuntimeError
        If embedding fails for a document (logged, then re-raised).
    """
    _validate_params(embedder, max_chunk_chars, min_chunk_chars, similarity_threshold, overlap_sentences)

    logger.info(
        "semantic_split_documents start docs=%d max_chars=%d min_chars=%d "
        "sim_threshold=%.2f overlap_sentences=%d",
        len(documents), max_chunk_chars, min_chunk_chars,
        similarity_threshold, overlap_sentences,
    )

    all_chunks: list[Document] = []

    for doc_idx, doc in enumerate(documents):
        source = doc.metadata.get("source", "unknown")
        text = doc.page_content
        if not text or not text.strip():
            logger.warning(
                "semantic_split_documents skipping empty doc doc_idx=%d source=%s",
                doc_idx, source,
            )
            continue

        sentences = _split_into_sentences(text)
        print(sentences)
        if not sentences:
            logger.warning(
                "semantic_split_documents no sentences extracted doc_idx=%d source=%s",
                doc_idx, source,
            )
            continue

        logger.info(
            "semantic_split_documents doc_idx=%d source=%s sentences=%d chars=%d",
            doc_idx, source, len(sentences), len(text),
        )

        # --- embed all sentences in one batch ---
        try:
            embeddings = embedder.embed_documents(sentences)
        except Exception as exc:
            logger.exception(
                "semantic_split_documents embedding failed doc_idx=%d source=%s: %s",
                doc_idx, source, exc,
            )
            raise RuntimeError(
                f"Embedding failed for document '{source}': {exc}"
            ) from exc

        if len(embeddings) != len(sentences):
            msg = (
                f"Embedder returned {len(embeddings)} vectors for "
                f"{len(sentences)} sentences (source={source})"
            )
            logger.error("semantic_split_documents %s", msg)
            raise RuntimeError(msg)

        # --- group sentences into semantic chunks ---
        groups: list[list[str]] = []
        current_group: list[str] = [sentences[0]]
        current_chars = len(sentences[0])

        for i in range(1, len(sentences)):
            sim = _cosine_similarity(embeddings[i - 1], embeddings[i])
          
            sent_len = len(sentences[i])
            print(sentences[i-1],sentences[i],sim)

            # Would adding this sentence exceed the hard char limit?
            would_exceed = (current_chars + sent_len + 1) > max_chunk_chars

            if sim >= similarity_threshold and not would_exceed:
                # Semantically similar & fits → keep accumulating
                print("these sentance are simiar and adding together",sentences[i-1],sentences[i],sim)
                current_group.append(sentences[i])
                current_chars += sent_len + 1  # +1 for joining space
            else:
                # Semantic break or size limit → finalise current group
                print("not adding",sentences[i-1],sentences[i],sim)
                groups.append(current_group)

                logger.debug(
                    "semantic_split_documents break at sentence %d sim=%.3f "
                    "exceeded=%s chars=%d",
                    i, sim, would_exceed, current_chars,
                )
                current_group = [sentences[i]]

                current_chars = sent_len
            print("current_group",current_group)
            print("groups",groups)

        # Don't forget the last group
        groups.append(current_group)
        
   

        # --- merge tiny trailing group into previous ---
        # if len(groups) > 1:
        #     last_text = " ".join(groups[-1])
        #     if len(last_text) < min_chunk_chars:
        #         logger.debug(
        #             "semantic_split_documents merging tiny last group (%d chars) "
        #             "into previous group",
        #             len(last_text),
        #         )
        #         groups[-2].extend(groups[-1])
        #         groups.pop()

        # --- build final chunk strings with optional overlap ---
        # chunk_texts = _build_chunks_from_groups(groups, overlap_sentences)
        chunk_texts = groups
        # --- wrap into Document objects ---
        for chunk_idx, chunk_text in enumerate(chunk_texts):
            meta = {**doc.metadata}
            all_chunks.append(Document(page_content=" ".join(chunk_text), metadata=meta))

        logger.info(
            "semantic_split_documents doc_idx=%d source=%s produced %d chunks",
            doc_idx, source, len(chunk_texts),
        )

    logger.info(
        "semantic_split_documents done total_chunks=%d from %d docs",
        len(all_chunks), len(documents),
    )
    return all_chunks

