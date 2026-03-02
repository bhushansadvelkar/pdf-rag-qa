import argparse

from pdf_rag_qa.config import get_settings
from pdf_rag_qa.embeddings import EmbeddingModel
from pdf_rag_qa.ingestion import ingest_pdf
from pdf_rag_qa.qa import answer_query
from pdf_rag_qa.vector_store import VectorStore


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PDF RAG QA assistant")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a PDF into vector DB")
    ingest_parser.add_argument("pdf_path", help="Path to PDF file")

    ask_parser = subparsers.add_parser("ask", help="Ask a question against indexed PDFs")
    ask_parser.add_argument("query", help="Question to ask")

    subparsers.add_parser("stats", help="Show vector store stats")
    subparsers.add_parser("db-init", help="Validate PostgreSQL/pgvector setup")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    settings = get_settings()

    if args.command == "ingest":
        embedder = EmbeddingModel(settings.embedding_model)
        store = VectorStore(settings)
        count = ingest_pdf(args.pdf_path, embedder=embedder, store=store)
        print(f"Ingested {count} chunks from {args.pdf_path}")
        return

    if args.command == "ask":
        result = answer_query(args.query, settings=settings)
        print("\nAnswer:\n")
        print(result.answer.strip())
        print("\nSources:\n")
        for chunk in result.chunks:
            print(f"- [{chunk.source} p.{chunk.page_number}] distance={chunk.distance:.4f}")
        return

    if args.command == "stats":
        store = VectorStore(settings)
        print(f"Table: {settings.pg_table}")
        print(f"Chunks stored: {store.count()}")
        return

    if args.command == "db-init":
        store = VectorStore(settings)
        print("Database connection OK")
        print(f"Table: {settings.pg_table}")
        print(f"Embedding dimensions: {settings.vector_dimensions}")
        print(f"Current chunks: {store.count()}")
        return


if __name__ == "__main__":
    main()
