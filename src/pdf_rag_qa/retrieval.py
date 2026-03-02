from pdf_rag_qa.embeddings import EmbeddingModel
from pdf_rag_qa.models import RetrievedChunk
from pdf_rag_qa.vector_store import VectorStore


def retrieve_relevant_chunks(
    query: str,
    embedder: EmbeddingModel,
    store: VectorStore,
    top_k: int,
) -> list[RetrievedChunk]:
    query_embedding = embedder.embed_query(query)
    return store.search(query_embedding=query_embedding, top_k=top_k)
