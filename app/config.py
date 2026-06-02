"""Application settings loaded from environment variables."""

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is one level above app/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_provider: str = "mock"  # openrouter | huggingface | mock
    openrouter_api_key: str = ""

    @field_validator("llm_provider")
    @classmethod
    def normalize_provider(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("openrouter_api_key", "huggingface_api_key")
    @classmethod
    def strip_keys(cls, v: str) -> str:
        return v.strip()
    openrouter_model: str = "openai/gpt-4o-mini"
    huggingface_api_key: str = ""
    huggingface_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # Retrieval
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_top_k: int = 10
    default_db_id: str = "dw"

    # Data paths
    data_dir: Path = PROJECT_ROOT / "data"
    sqlite_path: Path = PROJECT_ROOT / "data" / "beaver.db"
    dev_dw_path: Path = PROJECT_ROOT / "data" / "dev_dw.json"
    dev_tables_path: Path = PROJECT_ROOT / "data" / "dev_tables.json"

    # Validation
    max_question_length: int = 2000
    benchmark_sample_size: int = 25

    @property
    def has_llm_api(self) -> bool:
        if self.llm_provider == "openrouter":
            return bool(self.openrouter_api_key)
        if self.llm_provider == "huggingface":
            return bool(self.huggingface_api_key)
        return False


def get_settings() -> Settings:
    """Fresh settings each call so .env changes apply after server restart."""
    return Settings()
