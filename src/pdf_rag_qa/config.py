from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    pg_dsn: str = os.getenv("PG_DSN", "")
    pg_host: str = os.getenv("PG_HOST", "127.0.0.1")
    pg_port: int = int(os.getenv("PG_PORT", "5432"))
    pg_database: str = os.getenv("PG_DATABASE", "pdf_rag")
    pg_user: str = os.getenv("PG_USER", "postgres")
    pg_password: str = os.getenv("PG_PASSWORD", "postgres")
    pg_sslmode: str = os.getenv("PG_SSLMODE", "prefer")
    pg_channel_binding: str = os.getenv("PG_CHANNEL_BINDING", "prefer")
    pg_table: str = os.getenv("PG_TABLE", "document_chunks")
    vector_dimensions: int = int(os.getenv("VECTOR_DIMENSIONS", "384"))
    top_k: int = int(os.getenv("TOP_K", "5"))


def get_settings() -> Settings:
    return Settings()
