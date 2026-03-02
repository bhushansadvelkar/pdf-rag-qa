from typing import Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pdf_rag_qa.config import get_settings
from pdf_rag_qa.embeddings import EmbeddingModel
from pdf_rag_qa.ingestion import ingest_pdf
from pdf_rag_qa.qa import answer_query
from pdf_rag_qa.vector_store import VectorStore


class IngestRequest(BaseModel):
    pdf_path: str = Field(..., description="Local path to PDF file")


class AskRequest(BaseModel):
    query: str = Field(..., description="User query")


app = FastAPI(title="PDF RAG QA")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, Union[int, str]]:
    settings = get_settings()
    try:
        embedder = EmbeddingModel(settings.embedding_model)
        store = VectorStore(settings)
        count = ingest_pdf(req.pdf_path, embedder=embedder, store=store)
        return {"message": f"Ingested from {req.pdf_path}", "chunks": count}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, object]:
    settings = get_settings()
    try:
        result = answer_query(req.query, settings=settings)
        sources = [
            {
                "source": chunk.source,
                "page_number": chunk.page_number,
                "distance": chunk.distance,
                "text": chunk.text,
            }
            for chunk in result.chunks
        ]
        return {"answer": result.answer, "sources": sources}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
