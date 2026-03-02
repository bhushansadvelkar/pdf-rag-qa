# PDF RAG QA — Demo & Architecture Overview

A one-page overview for demos and interviews: what RAG we use, which vector store, how embeddings work, and how the code is structured.

---

## 1. What is RAG (in this project)

**RAG = Retrieval-Augmented Generation.** The assistant does not answer from memory; it first **retrieves** relevant text from your documents, then **generates** an answer from that context.

**Flow:**

```
PDF → Extract text → Chunk → Embed chunks → Store in vector DB
                                                      ↓
User question → Embed query → Similarity search → Top-K chunks → LLM → Answer + citations
```

- **Retrieval:** Embed the user query, find the most similar stored chunks (cosine similarity), return top-K.
- **Generation:** Pass those chunks as context to an LLM (OpenAI or Ollama) with a strict “answer only from context, cite source and page” prompt.

Relevant code: `qa.py` orchestrates retrieval + generation; `retrieval.py` does the search; `llm.py` builds the prompt and calls the LLM.

---

## 2. Vector store

**Technology:** **PostgreSQL + pgvector** (not ChromaDB, FAISS, or Pinecone).

- **Where:** `src/pdf_rag_qa/vector_store.py`
- **Connection:** Configurable via `PG_*` env vars (host, port, database, user, password, sslmode). Works with local Postgres or Neon.
- **Schema:** One table (e.g. `document_chunks`) with:
  - `id` (TEXT, primary key)
  - `source` (TEXT, e.g. filename)
  - `page_number` (INTEGER)
  - `content` (TEXT, chunk text)
  - `embedding` (VECTOR(384), dense vector)
  - `created_at` (TIMESTAMPTZ)
- **Similarity:** Cosine distance via pgvector operator `<=>`. Search: `ORDER BY embedding <=> query_vector LIMIT k`.
- **Index:** IVFFlat on `embedding` with `vector_cosine_ops` for approximate nearest neighbour; fallback to exact scan when index returns no rows (e.g. on some cloud Postgres setups).

So: **vector store = Postgres with pgvector**; all vector logic is in `vector_store.py`.

---

## 3. Embeddings

**Technology:** **Sentence Transformers** (local models, no API key required for embeddings).

- **Where:** `src/pdf_rag_qa/embeddings.py`
- **Model:** Configurable; default `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- **How:**
  - **Documents:** `embed_documents(texts)` → encode batch of chunk texts, normalize vectors, return list of 384-d vectors.
  - **Query:** `embed_query(query)` → encode the user question the same way (same model, same normalization).
- **Why normalize:** So we can use cosine similarity (or inner product) in pgvector consistently.

Ingestion uses `embed_documents`; retrieval uses `embed_query` + vector store search.

---

## 4. Overall structure

**Pipeline:**

| Step            | Purpose                    | Module / file        |
|-----------------|----------------------------|----------------------|
| Load PDF        | Extract text per page      | `pdf_loader.py`      |
| Chunk           | Split into semantic chunks | `chunking.py`        |
| Embed           | Turn chunks into vectors   | `embeddings.py`      |
| Store           | Persist in Postgres+pgvector | `vector_store.py`  |
| Ingest orchestration | Wire PDF → chunks → embed → store | `ingestion.py` |
| Retrieve        | Embed query, search top-K | `retrieval.py`       |
| Generate        | LLM answer from context   | `llm.py`             |
| QA orchestration| Retrieve + generate        | `qa.py`              |

**Entrypoints:**

- **CLI:** `cli.py` — commands `ingest`, `ask`, `stats`, `db-init`.
- **API:** `api.py` — FastAPI app; `POST /ingest`, `POST /ask`, `GET /health`.

**Config:** `config.py` — reads env (e.g. `PG_*`, `OPENAI_*`, `OLLAMA_*`, `EMBEDDING_MODEL`, `TOP_K`).

**Data shapes:** `models.py` — `Chunk` (id, source, page_number, text), `RetrievedChunk` (same + distance).

---

## 5. Quick demo flow

```bash
# Setup (once)
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # set PG_* and optionally LLM_PROVIDER=ollama

# Load env, check DB, ingest, ask
set -a; source .env; set +a
pdf-rag db-init
pdf-rag ingest market_info.pdf
pdf-rag ask "why market is down?"
```

This shows: **RAG** (retrieve then generate), **vector store** (Postgres+pgvector), **embeddings** (Sentence Transformers), and **structure** (ingestion → retrieval → LLM in `ingestion.py`, `retrieval.py`, `qa.py`, `llm.py`).
