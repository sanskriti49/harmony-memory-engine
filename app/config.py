from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "harmony-memory"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    database_url: str = "sqlite:///./data/harmony_memory.db"
    checkpoint_db_path: str = "./data/graph_checkpoints.db"
    embedding_model: str = "all-MiniLM-L6-v2"

    llm_provider: Literal["groq", "gemini", "openai", "openai_compatible", "ollama", "mock"] = "mock"
    llm_model: str = ""
    llm_allow_inference: bool = False
    llm_extraction_model: str = ""
    llm_reconciliation_model: str = ""
    llm_response_model: str = ""
    llm_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    google_api_key: SecretStr = SecretStr("")
    llm_base_url: str = ""
    llm_timeout_s: float = Field(default=30.0, gt=0, le=120)
    llm_max_retries: int = Field(default=1, ge=0, le=3)
    llm_validation_retries: int = Field(default=1, ge=0, le=1)
    # Longest provider Retry-After we will sleep for before giving up on a call.
    llm_max_retry_wait_s: float = Field(default=5.0, ge=0, le=60)

    # "background": ordinary extraction runs after the reply on a worker thread.
    # "sync": extraction completes before the turn returns (deterministic eval).
    extraction_mode: Literal["background", "sync"] = "background"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def sqlite_path(self) -> str:
        prefix = "sqlite:///"
        return self.database_url[len(prefix):] if self.database_url.startswith(prefix) else self.database_url


settings = Settings()
