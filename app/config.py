from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "ResolveAI"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    hf_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    llm_provider: str = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: Path = BASE_DIR / "data" / "chroma"
    sqlite_path: Path = BASE_DIR / "data" / "resolveai.db"
    orders_path: Path = BASE_DIR / "data" / "orders.json"
    documents_dir: Path = BASE_DIR / "data" / "documents"
    eval_questions_path: Path = BASE_DIR / "data" / "eval" / "questions.json"
    eval_results_dir: Path = BASE_DIR / "data" / "eval" / "results"
    api_base_url: str = "http://127.0.0.1:8000"
    retrieval_k: int = 5
    min_relevance: float = 0.28
    chunk_size: int = 1000
    chunk_overlap: int = 150
    prompt_version: str = "v2"
    max_upload_mb: int = 15
    seed_documents: bool = True

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def effective_provider(self) -> str:
        provider = self.llm_provider.strip().lower()
        if provider == "auto":
            return "gemini" if self.gemini_api_key else "offline"
        if provider == "gemini" and not self.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini requires GEMINI_API_KEY")
        if provider not in {"offline", "gemini", "hf"}:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.llm_provider}")
        return provider


@lru_cache
def get_settings() -> Settings:
    return Settings()
