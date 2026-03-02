from dataclasses import dataclass

from pdf_rag_qa.config import Settings
from pdf_rag_qa.embeddings import EmbeddingModel
from pdf_rag_qa.llm import generate_grounded_answer
from pdf_rag_qa.models import RetrievedChunk
from pdf_rag_qa.retrieval import retrieve_relevant_chunks
from pdf_rag_qa.vector_store import VectorStore


@dataclass(frozen=True)
class QAResult:
    answer: str
    chunks: list[RetrievedChunk]


def answer_query(query: str, settings: Settings) -> QAResult:
    embedder = EmbeddingModel(settings.embedding_model)
    store = VectorStore(settings)
    chunks = retrieve_relevant_chunks(
        query=query,
        embedder=embedder,
        store=store,
        top_k=settings.top_k,
    )
    answer = generate_grounded_answer(
        query=query,
        chunks=chunks,
        llm_provider=settings.llm_provider,
        api_key=settings.openai_api_key,
        openai_model=settings.openai_model,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
    )
    return QAResult(answer=answer, chunks=chunks)
