# RAG System Architecture

A provider-agnostic Retrieval-Augmented Generation system built as a reusable FastAPI module. Every component -- embedding model, LLM, and vector database -- is swappable through environment variables without changing code.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Directory Structure](#directory-structure)
3. [Data Flow](#data-flow)
4. [Provider System](#provider-system)
5. [Embedding Providers](#embedding-providers)
6. [LLM Providers](#llm-providers)
7. [Vector Store](#vector-store)
8. [Document Ingestion](#document-ingestion)
9. [Retrieval & RAG Query](#retrieval--rag-query)
10. [Hybrid Search](#hybrid-search)
11. [Reranking](#reranking)
12. [Query Expansion](#query-expansion)
13. [API Endpoints](#api-endpoints)
14. [Configuration Reference](#configuration-reference)
15. [Switching Providers](#switching-providers)
16. [Design Decisions & Rationale](#design-decisions--rationale)

---

## Architecture Overview

The system follows a **provider pattern**: each concern (embedding, generation, storage) is defined by an abstract base class with concrete implementations for each vendor. A central configuration module (`rag/config.py`) reads environment variables and returns the active provider as a singleton.

```
┌─────────────────────────────────────────────────────┐
│                   rag/config.py                     │
│   get_embedder()  get_llm()  get_vector_store()     │
└──────┬──────────────┬─────────────┬─────────────────┘
       │              │             │
  ┌────▼────┐   ┌─────▼─────┐  ┌───▼────────┐
  │Embedding│   │    LLM    │  │VectorStore │
  │ Provider│   │  Provider │  │  Provider  │
  └─────────┘   └───────────┘  └────────────┘
   HuggingFace   Gemini         Qdrant
   Gemini        OpenAI         (extensible)
   OpenAI        Anthropic
```

The same embedding instance is shared between indexing and retrieval. This is **critical** -- using different models for ingestion and query would produce incomparable vectors.

---

## Directory Structure

```
rag/
├── __init__.py
├── config.py              # Factory functions, singletons, env-var driven
├── embeddings/
│   ├── base.py            # BaseEmbedder ABC
│   ├── huggingface.py     # sentence-transformers (bge-m3, MiniLM, any HF model)
│   ├── gemini.py          # Google Gemini embedding API
│   └── openai.py          # OpenAI embedding API
├── llm/
│   ├── base.py            # BaseLLM ABC
│   ├── huggingface.py     # Local HF LLMs (e.g. GLM-4 chat)
│   ├── gemini.py          # Google Gemini chat
│   ├── openai.py          # OpenAI chat
│   └── anthropic.py       # Anthropic Claude
├── vectorstore/
│   ├── base.py            # BaseVectorStore ABC
│   └── qdrant.py          # Qdrant (Docker or Cloud, hybrid dense+sparse)
├── indexing/
│   ├── loader.py          # File extraction: PDF, DOCX, TXT, UploadFile
│   ├── splitter.py        # RecursiveCharacterTextSplitter wrapper
│   └── sparse.py          # BM25-style sparse encoder for hybrid search
├── reranker/
│   ├── base.py            # BaseReranker ABC
│   └── cross_encoder.py   # Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
└── retriever/
    ├── retriever.py       # Retrieval + hybrid search + reranking + RAG answers
    └── query_expansion.py # LLM-based query expansion
```

---

## Data Flow

### Ingestion

```
File/Text ──▶ loader.py (extract text)
         ──▶ splitter.py (chunk into ~800 char pieces)
         ──▶ embedder.embed_documents() (vectorize chunks)
         ──▶ vector_store.add() (store in Qdrant with metadata)
         ──▶ Postgres Document record (title, source, category, status, chunk_count)
```

### Retrieval

```
Query ──▶ embedder.embed_query() (vectorize the question)
      ──▶ vector_store.search() (filtered cosine similarity, top-k)
      ──▶ [optional] llm.generate() (answer from context)
      ──▶ Response: {answer, sources[]}
```

### Deletion

```
Document ID ──▶ vector_store.delete_by_document_id() (filter on metadata)
            ──▶ Postgres DELETE
```

No junction table needed. The `document_id` stored in each Qdrant point's metadata handles the association.

---

## Provider System

Each provider layer follows the same pattern:

1. **Abstract base** (`base.py`) defines the interface via ABC
2. **Concrete implementations** each wrap a specific vendor SDK
3. **Factory function** in `config.py` reads env vars, creates the right implementation, and caches it

This means adding a new provider (e.g., Cohere embeddings) requires:
1. Create `rag/embeddings/cohere.py` implementing `BaseEmbedder`
2. Add an `if provider == "cohere"` branch in `get_embedder()`

No other code changes needed.

---

## Embedding Providers

### Interface (`BaseEmbedder`)

| Method | Purpose |
|---|---|
| `embed_documents(texts: list[str]) -> list[list[float]]` | Batch embed for indexing |
| `embed_query(text: str) -> list[float]` | Single embed for retrieval |
| `dimension -> int` | Vector size (used to create the Qdrant collection) |

### Available Providers

| Provider | Env Value | Default Model | Dimensions | Notes |
|---|---|---|---|---|
| HuggingFace | `huggingface` | `BAAI/bge-m3` | 1024 | Runs locally, no API key, multilingual |
| Gemini | `gemini` | `gemini-embedding-exp-03-07` | 3072 | Requires `GEMINI_API_KEY` |
| OpenAI | `openai` | `text-embedding-3-small` | 1536 | Requires `OPENAI_API_KEY` |

### Why BAAI/bge-m3 as Default

- **Multilingual**: supports 100+ languages out of the box
- **No API key**: runs locally via sentence-transformers, zero external dependencies
- **Strong performance**: competitive with API-based models on MTEB benchmarks
- **1024 dimensions**: good balance between quality and storage/speed
- **Perfect for a template**: works immediately after `pip install`, no configuration needed

---

## LLM Providers

### Interface (`BaseLLM`)

| Method | Purpose |
|---|---|
| `generate(system_prompt: str, user_prompt: str) -> str` | Generate text given instructions + input |

### Available Providers

| Provider | Env Value | Default Model | Notes |
|---|---|---|---|
| HuggingFace | `huggingface` | `THUDM/glm-4-9b-chat` | Local HF model (GLM-4 chat); can be switched to GLM-5 or smaller variants |
| Gemini | `gemini` | `gemini-2.0-flash` | Requires `GEMINI_API_KEY` |
| OpenAI | `openai` | `gpt-4o-mini` | Requires `OPENAI_API_KEY` |
| Anthropic | `anthropic` | `claude-sonnet-4-20250514` | Requires `ANTHROPIC_API_KEY` |

---

## Vector Store

### Interface (`BaseVectorStore`)

| Method | Purpose |
|---|---|
| `add(vectors, documents, metadatas, sparse_vectors?) -> list[str]` | Store dense + optional sparse vectors with text + metadata |
| `search(query_vector, k, filters) -> list[dict]` | Dense-only cosine similarity search with metadata filters |
| `hybrid_search(query_vector, sparse_vector, k, prefetch_limit, filters) -> list[dict]` | Hybrid dense + sparse search with Reciprocal Rank Fusion |
| `delete_by_document_id(document_id) -> int` | Delete all points for a document |

### Qdrant Implementation

- **Auto-creates collection** on first use with correct vector dimension
- **Hybrid named vectors**: each point stores a dense embedding and a BM25-style sparse vector under different names
- **Metadata stored per point**: `document_id`, `category`, `title`, `source`, `text`
- **Deletion**: uses Qdrant filter on `document_id` field (no junction table)
- **Deployment**: Docker container locally, Qdrant Cloud in production (config-driven)

### Why Qdrant over ChromaDB

- **Production-grade**: designed for scale, with clustering and replication
- **Filtering**: first-class support for payload (metadata) filtering before vector search
- **Performance**: HNSW index with quantization, consistently fast at scale
- **API maturity**: stable gRPC + REST APIs with official Python client
- **Docker-native**: single `docker run` or docker-compose service, no ONNX runtime downloads

---

## Document Ingestion

### Loader (`rag/indexing/loader.py`)

Supports extracting text from:

| Format | Library | Extensions |
|---|---|---|
| PDF | PyPDF2 | `.pdf` |
| Word | python-docx | `.docx`, `.doc` |
| Plain text | built-in | `.txt`, `.md`, `.csv` |

Two entry points:
- `load_upload_file(file: UploadFile)` -- for file uploads (auto-detects format by extension)
- `load_text_content(text, source)` -- wraps raw text into a LangChain Document

### Splitter (`rag/indexing/splitter.py`)

Uses LangChain's `RecursiveCharacterTextSplitter` with:
- **Chunk size**: 800 characters (fits well within most embedding model context windows)
- **Overlap**: 200 characters (preserves context at chunk boundaries)
- **Separator hierarchy**: `\n\n` → `\n` → `. ` → ` ` → `""` (paragraph → line → sentence → word → character)

### Why These Defaults

- **800 chars**: roughly 150-200 tokens. Large enough to capture a complete thought, small enough for precise retrieval. Research shows 200-500 token chunks work best for most RAG tasks.
- **200 char overlap**: ~25% overlap ensures that information at chunk boundaries isn't lost. Important for sentences that span chunk boundaries.
- **Separator hierarchy**: `RecursiveCharacterTextSplitter` tries the first separator first and falls back. This preserves natural document structure (paragraphs > lines > sentences) as much as possible.

---

## Retrieval & RAG Query

### `retrieve()` -- Hybrid or Dense Semantic Search

1. Embeds the query using `get_embedder().embed_query()`
2. Builds Qdrant metadata filters from optional `category`, `title`, `source`
3. Optionally builds a sparse BM25-style vector with `build_sparse_vector()`
4. Runs either:
   - `vector_store.hybrid_search()` (dense + sparse with RRF), or
   - `vector_store.search()` (dense-only)
5. Returns raw chunks with text, metadata, and scores

Hybrid search combines **exact keyword matches** (BM25 sparse) with **semantic similarity** (dense), fixing dense models' blind spot on rare terms (IDs, error codes, SKUs).

### `query_with_llm()` -- Full RAG Pipeline (Expansion → Hybrid → Rerank → LLM)

1. Optionally calls `expand_query()` to generate alternative phrasings via the configured LLM
2. For each query (original + expansions), calls `retrieve()` (usually in hybrid mode)
3. Deduplicates chunks across all queries
4. Optionally calls the cross-encoder `reranker` to rescore chunks for this specific query
5. Formats the final top-k chunks into a numbered context block
6. Sends context + question to `get_llm().generate()` with a RAG system prompt
7. Returns the LLM answer plus source chunks (including rerank scores when available)

Query expansion improves **recall** for short/ambiguous queries by covering vocabulary mismatch between user wording and docs. Reranking improves **precision** by asking a cross-encoder, “does this chunk actually answer this query?” instead of relying only on approximate cosine similarity.

---

## Hybrid Search

Hybrid search is implemented with Qdrant’s **Query API** and **Reciprocal Rank Fusion (RRF)**:

- At **index time** each chunk stores:
  - a dense embedding from the configured embedder
  - a hashed BM25-style sparse vector built from its tokens
- At **query time**:
  - the query is embedded once (dense) and tokenized once (sparse)
  - Qdrant runs two prefetches: dense kNN and sparse BM25 search
  - results are fused with RRF, so chunks that rank highly in both lists get a strong combined score

This covers complementary failure modes: dense handles paraphrases/synonyms; sparse nails exact IDs, names, error codes, and rare tokens.

---

## Reranking

Reranking is a **second stage** that runs after initial retrieval:

- Stage 1 (retrieval): Qdrant returns a wider set of candidates (e.g. top 50)
- Stage 2 (reranking): a cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) scores each (query, chunk) pair jointly

The cross-encoder reads the query and chunk together, so it can down-rank passages that are topically related but do not actually answer the question, and promote chunks that are the best direct answers even if their dense similarity rank was lower.

---

## Query Expansion

Query expansion uses the configured LLM to generate several alternative phrasings of the user’s question:

- The model is prompted to output N standalone search queries with different vocabulary or style
- All queries (original + expansions) are sent through the retrieval pipeline (usually hybrid)
- Results are **unioned and deduplicated** before an optional reranking step

This improves recall for vague, conversational, or very short queries by sampling more of the embedding space around the user’s intent and better matching how documentation phrases concepts.

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents/` | Ingest from JSON `{content, title?, source?, category?}` |
| `POST` | `/documents/upload` | Ingest from file upload (multipart form-data) |
| `POST` | `/documents/query` | Full RAG: retrieve + LLM answer |
| `GET` | `/documents/search` | Raw semantic search (no LLM) |
| `GET` | `/documents/` | List all documents |
| `GET` | `/documents/{id}` | Get single document |
| `DELETE` | `/documents/{id}` | Delete document + its vectors |

---

## Configuration Reference

All configuration is via environment variables. Copy `.env.example` as `.env` and customize.

### Embedding

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface`, `gemini`, or `openai` |
| `EMBEDDING_MODEL` | (per provider) | Model name override |

### LLM

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `huggingface` | `huggingface`, `gemini`, `openai`, or `anthropic` |
| `LLM_MODEL` | (per provider) | Model name override (e.g. `THUDM/glm-4-9b-chat`) |

### Reranker

| Variable | Default | Description |
|---|---|---|
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model used for reranking |

### Vector Store

| Variable | Default | Description |
|---|---|---|
| `VECTOR_STORE_PROVIDER` | `qdrant` | Currently only `qdrant` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | (empty) | API key for Qdrant Cloud |
| `QDRANT_COLLECTION` | `rag_documents` | Collection name |

### API Keys

| Variable | Needed When |
|---|---|
| `GEMINI_API_KEY` | Embedding or LLM provider is `gemini` |
| `OPENAI_API_KEY` | Embedding or LLM provider is `openai` |
| `ANTHROPIC_API_KEY` | LLM provider is `anthropic` |

---

## Switching Providers

### Example: Switch from local bge-m3 to OpenAI embeddings

```env
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
OPENAI_API_KEY=sk-...
```

**Important**: Changing the embedding model invalidates all existing vectors. You must re-ingest all documents after switching, or create a new Qdrant collection.

### Example: Switch LLM from Gemini to Anthropic Claude

```env
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-20250514
ANTHROPIC_API_KEY=sk-ant-...
```

LLM changes are safe -- no re-ingestion needed.

### Example: Switch to Qdrant Cloud

```env
QDRANT_URL=https://your-cluster.qdrant.io:6333
QDRANT_API_KEY=your-api-key
```

---

## Design Decisions & Rationale

### 1. Provider Pattern over Hard-Coded SDKs

**Decision**: Abstract base classes with factory functions instead of directly using vendor SDKs.

**Why**: A RAG template should work for any project. Hard-coding Gemini or OpenAI creates vendor lock-in. The provider pattern means switching from Gemini to a local model is a one-line `.env` change, not a code refactor.

### 2. Singleton Providers via `lru_cache`

**Decision**: Each `get_*()` function is cached, so only one instance of each provider exists.

**Why**: Embedding models (especially local ones like bge-m3) are expensive to load. Loading the same 500MB model on every request would be catastrophic. The singleton ensures the model loads once at first use and stays in memory.

### 3. Qdrant with Metadata Instead of Junction Table

**Decision**: Store `document_id` in each Qdrant point's payload. Delete by filtering on this field. No SQL junction table.

**Why**: The junction table (`document_vectors`) was a maintenance burden -- it required keeping two systems in sync, added SQL writes for every vector, and complicated deletion. Qdrant's payload filtering handles the association natively. Deletion is a single Qdrant API call with a filter, not a SQL query + multiple deletes.

### 4. Separate `retrieve()` and `query_with_llm()`

**Decision**: Two functions and two API endpoints -- one for raw search, one for full RAG.

**Why**: Not every use case needs LLM generation. Sometimes you just want the relevant chunks (for display, debugging, or feeding to a different system). Separating them provides flexibility and makes the search endpoint much cheaper to call.

### 5. RecursiveCharacterTextSplitter with Fixed Defaults

**Decision**: 800-char chunks, 200-char overlap, paragraph-first separator hierarchy.

**Why**: The previous splitter had two problems: (a) redundant manual `\n\n` paragraph splitting before giving to RCTS (which already does this), and (b) a misleadingly small default of 50 chars. The new defaults follow established RAG best practices -- chunks of 150-200 tokens with ~25% overlap consistently perform well across tasks.

### 6. Lazy Imports in Factory Functions

**Decision**: Each provider SDK is imported inside its `if` branch, not at the top of `config.py`.

**Why**: If a user only uses HuggingFace embeddings, they shouldn't need `openai` or `anthropic` installed. Lazy imports mean only the active provider's dependencies are required. This keeps the template lightweight -- install only what you use.
