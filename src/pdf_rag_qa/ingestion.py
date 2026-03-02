from pathlib import Path
from uuid import uuid4

from pdf_rag_qa.chunking import chunk_pages
from pdf_rag_qa.embeddings import EmbeddingModel
from pdf_rag_qa.models import Chunk
from pdf_rag_qa.pdf_loader import extract_pdf_pages
from pdf_rag_qa.vector_store import VectorStore


def ingest_pdf(
    pdf_path: str,
    embedder: EmbeddingModel,
    store: VectorStore,
) -> int:
    source = Path(pdf_path).name
    pages = extract_pdf_pages(pdf_path)
    page_chunks = chunk_pages(pages)

    chunks: list[Chunk] = [
        Chunk(
            id=str(uuid4()),
            source=source,
            page_number=page_number,
            text=text,
        )
        for page_number, text in page_chunks
    ]

    if not chunks:
        return 0

    texts = [chunk.text for chunk in chunks]
    embeddings = embedder.embed_documents(texts)
    metadatas = [
        {"source": chunk.source, "page_number": chunk.page_number} for chunk in chunks
    ]
    ids = [chunk.id for chunk in chunks]

    store.add_chunks(ids=ids, embeddings=embeddings, texts=texts, metadatas=metadatas)
    return len(chunks)
