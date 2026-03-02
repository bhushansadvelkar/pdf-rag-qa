# PDF RAG QA Assistant

Document-aware AI assistant that:

- Ingests PDF documents
- Splits text into semantic chunks
- Generates embeddings
- Stores embeddings in a vector database
- Retrieves relevant chunks for a query
- Uses an LLM to generate grounded answers with citations

## Tech Stack

- Python
- `pypdf` for PDF parsing
- Sentence Transformers for embeddings
- PostgreSQL + `pgvector` as vector database
- OpenAI or Ollama for grounded response generation
- FastAPI for HTTP API

## Project Structure

```text
src/pdf_rag_qa/
  api.py          # FastAPI service
  cli.py          # CLI entrypoint
  chunking.py     # Semantic chunking logic
  config.py       # Environment settings
  embeddings.py   # Embedding model wrapper
  ingestion.py    # PDF ingestion pipeline
  llm.py          # Grounded LLM response generation
  pdf_loader.py   # PDF text extraction
  qa.py           # Query orchestration
  retrieval.py    # Vector retrieval
  vector_store.py # pgvector adapter
```

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -e .
```

3. Configure environment variables:

```bash
cp .env.example .env
```

Set:

- `LLM_PROVIDER` (default: `auto`; values: `auto`, `openai`, `ollama`)
- `OPENAI_API_KEY` (required only when using OpenAI)

Optional:

- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `OLLAMA_BASE_URL` (default: `http://127.0.0.1:11434`)
- `OLLAMA_MODEL` (default: `llama3.1:8b`)
- `EMBEDDING_MODEL` (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `PG_HOST` (default: `127.0.0.1`)
- `PG_PORT` (default: `5432`)
- `PG_DATABASE` (default: `pdf_rag`)
- `PG_USER` (default: `postgres`)
- `PG_PASSWORD` (default: `postgres`)
- `PG_SSLMODE` (default: `prefer`)
- `PG_TABLE` (default: `document_chunks`)
- `VECTOR_DIMENSIONS` (default: `384`)
- `TOP_K` (default: `5`)

### PostgreSQL + pgvector setup

Make sure your PostgreSQL instance has the pgvector extension available.

Example SQL (run once):

```sql
CREATE DATABASE pdf_rag;
\c pdf_rag
CREATE EXTENSION IF NOT EXISTS vector;
```

The app auto-creates the chunks table and index on first run.

### Run Without OpenAI Key (Local Ollama)

1. Install and start Ollama:

```bash
ollama serve
```

2. Pull a model:

```bash
ollama pull llama3.1:8b
```

3. In `.env`, set:

```bash
LLM_PROVIDER=ollama
OPENAI_API_KEY=
OLLAMA_MODEL=llama3.1:8b
```

## How to run

1. **Setup** (one-time)
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   cp .env.example .env
   ```
   Edit `.env`: set `PG_HOST`, `PG_USER`, `PG_PASSWORD`, etc. (or use Neon/Postgres connection details). For local LLM, set `LLM_PROVIDER=ollama` and install Ollama + pull a model.

2. **Load env and check DB**
   ```bash
   set -a; source .env; set +a
   pdf-rag db-init
   ```
   You should see "Database connection OK" and current chunk count.

3. **Ingest a PDF**
   ```bash
   pdf-rag ingest /path/to/your.pdf
   ```

4. **Ask a question**
   ```bash
   pdf-rag ask "your question here?"
   ```

5. **Optional: run as API**
   ```bash
   uvicorn pdf_rag_qa.api:app --reload
   ```
   Then use `http://127.0.0.1:8000` (e.g. `POST /ingest`, `POST /ask`).

If `pdf-rag` is not found, use: `python -m pdf_rag_qa.cli ingest ...` and `python -m pdf_rag_qa.cli ask "..."`.

## CLI Usage

Ingest a PDF:

```bash
pdf-rag ingest /path/to/document.pdf
```

Ask a question:

```bash
pdf-rag ask "What are the key obligations in the contract?"
```

Check vector store stats:

```bash
pdf-rag stats
```

Validate DB and pgvector setup:

```bash
pdf-rag db-init
```

## API Usage

Run API server:

```bash
uvicorn pdf_rag_qa.api:app --reload
```

Ingest:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"pdf_path":"/absolute/path/to/file.pdf"}'
```

Ask:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"Summarize the return policy."}'
```

## Notes

- This implementation is local-first for ingestion and retrieval.
- LLM answers are constrained by retrieved context and include citations.
- Retrieval uses cosine similarity via pgvector.
- For production: add authentication, document deduplication, batching, and evaluation.
