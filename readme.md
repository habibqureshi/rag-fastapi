# FastAPI Base + RAG

A FastAPI base backend with authentication, authorization, and a **provider-agnostic RAG (Retrieval-Augmented Generation)** system. Use it as a template for apps that need document ingestion, vector search, and LLM-powered Q&A with configurable embedding and chat models.

**In short:** ingest documents (JSON text or file uploads: PDF, DOCX, TXT), chunk and embed them, store vectors in Qdrant, and query via semantic search or full RAG (retrieve context + LLM answer). Embedding and LLM providers (HuggingFace, Gemini, OpenAI, Anthropic) and the vector store (Qdrant) are swappable via environment variables.

## Features

- **Auth:** JWT authentication and role/permission-based authorization
- **Users / Roles / Permissions:** CRUD and custom logger
- **RAG:** Document ingestion (JSON or file upload), chunking, configurable embeddings (HuggingFace bge-m3, Gemini, OpenAI), **hybrid search (dense + BM25 sparse via Qdrant)**, **cross-encoder reranking**, **LLM-based query expansion**, vector store (Qdrant), and LLM generation (HuggingFace local models, Gemini, OpenAI, Anthropic)
- **Database:** MySQL for app data (users, documents metadata)
- **Docker:** Dockerfile and docker-compose (Postgres + Qdrant + backend, or run app locally with Qdrant in Docker)

## Local setup with Docker Compose (recommended)

**Prerequisites:** Docker and Docker Compose.

Docker Compose can run **MySQL**, **Qdrant** (vector DB for RAG), and the **backend**. The backend waits for dependencies to be healthy before starting. For RAG you need Qdrant; for app data the backend is configured for **MySQL** by default (see `.env` and `configs.py`). Use MySQL locally or via this compose file if you use the MySQL DDL (`ddl_mysql.sql`).

1. **Clone and go to the project directory**

   ```bash
   git clone <your-repo-url>
   cd run-yeah-be
   ```

2. **Create a `.env` file** in the project root (do not commit secrets). The backend container reads this. At minimum add:

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   ```

   Compose sets `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASS`, `DB_NAME` for the backend automatically. Add others as needed (e.g. `JWT_SECRET_KEY`, `JWT_REFRESH_SECRET_KEY`, `CORS_ORIGINS`). See **Environment Variables** below.  
   If `.env` is missing, create an empty file or one with only `GEMINI_API_KEY=...` so `docker compose` does not fail.

3. **Start services (MySQL, Qdrant, backend)**

   ```bash
   docker compose up -d
   ```

   This builds the backend image and starts the composed services. API is at **http://localhost:8000** (docs at http://localhost:8000/docs). Ensure `.env` matches the app’s database (MySQL or Postgres per your compose).

4. **View logs**

   ```bash
   docker compose logs -f backend
   ```

5. **Stop everything**

   ```bash
   docker compose down
   ```

Data is kept in Docker volumes (`rag-mysql-data` for MySQL, `run-yeah-qdrant` for Qdrant). Use `docker compose down -v` to remove the volumes and start with a fresh DB.

### Run only Qdrant in Docker (app on your machine)

If you prefer to run the app locally with `python main.py` and use Docker only for the vector DB:

1. Start only Qdrant: `docker compose up -d qdrant`
2. In `.env` set `QDRANT_URL=http://localhost:6333`, plus MySQL vars (`DB_HOST`, `DB_PORT=3306`, `DB_USER`, `DB_PASS`, `DB_NAME=rag`) and any API keys for your chosen RAG providers.
3. Create the MySQL database (named `rag`) and run `ddl_mysql.sql`, then: `python3 -m venv venv && source venv/bin/activate && pip install -e . && python main.py`

## Run Locally (without Docker Compose)

- **Python:** 3.12+
- **MySQL:** Create a database (e.g. `rag`), run `ddl_mysql.sql`, and set `DB_HOST`, `DB_PORT=3306`, `DB_USER`, `DB_PASS`, `DB_NAME` in `.env`.
- **Qdrant (for RAG):** Run Qdrant locally or in Docker; set `QDRANT_URL=http://localhost:6333` in `.env`.
- RAG providers (embedding/LLM) are configured via `EMBEDDING_PROVIDER`, `LLM_PROVIDER`, and optional API keys. See `.env.example` and `RAG_ARCHITECTURE.md`.

Then:

```bash
cd run-yeah-be
python3 -m venv venv
source venv/bin/activate
pip install -e .
python main.py
```

Start the server (alternative)

```bash
uvicorn main:app --reload --port 8000
```

## Test APIs

```bash
https://www.postman.com/test66-1494/workspace/habib-qureshi-public-workspace/collection/3348548-a131b711-dde9-40b4-8220-161fccbb671d
```

## Running on Docker

Build image

```bash
   docker build -t fastapibase .
```

Run container

```bash
  docker run -p 8000:8000 fastapibase
```

Run container in background

```bash
  docker run -d -p 8000:8000 fastapibase
```

Run container in background with env

```bash
  docker run -e VARIABLE=VALUE -d -p 8000:8000 fastapibase
```

## Custom logger output

![image](https://github.com/user-attachments/assets/add07161-523b-4969-8154-31c6cb421e97)

## Folder structure

![image](https://github.com/user-attachments/assets/090782e1-acc7-490b-9266-551b97c84884)

## Environment Variables

All environment variables are defined in `configs.py` with defaults. Copy `.env.example` to `.env` and set at least:

| Variable             | Description                           | Default                 |
| -------------------- | ------------------------------------- | ----------------------- |
| `DB_HOST`            | MySQL host                            | `localhost`             |
| `DB_PORT`            | MySQL port                            | `3306`                  |
| `DB_USER`            | Database user                         | `root`                  |
| `DB_PASS`            | Database password                     | (empty)                 |
| `DB_NAME`            | Database name                         | `rag`                   |
| `QDRANT_URL`         | Qdrant URL (RAG vector store)         | `http://localhost:6333` |
| `EMBEDDING_PROVIDER` | `huggingface` \| `gemini` \| `openai` | `huggingface`           |
| `LLM_PROVIDER`       | `huggingface` \| `gemini` \| `openai` \| `anthropic` | `huggingface` |
| `RERANKER_MODEL`     | Cross-encoder reranker model          | `cross-encoder/ms-marco-MiniLM-L-6-v2` |

Set API keys only for the providers you use: `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`. For full RAG and auth options see `configs.py` and `RAG_ARCHITECTURE.md`.
