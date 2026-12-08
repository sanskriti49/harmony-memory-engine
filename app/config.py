from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "harmony-memory"
    app_env: str = "development"
    debug: bool = True
    host: str = "127.0.0.1"
    port: int = 8000

    database_url: str = "sqlite:///./data/harmony_memory.db"
    checkpoint_db_path: str = "./data/graph_checkpoints.db"
    embedding_model: str = "all-MiniLM-L6-v2"

    # LLM provider: "groq" | "openai" | "openai_compatible" | "mock"
    llm_provider: str = "mock"
    llm_model: str = ""
    # Optional cheaper model for extraction/reconciliation; defaults to llm_model.
    llm_extraction_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    # Longest provider Retry-After we will sleep for before giving up on a call.
    llm_max_retry_wait_s: float = 30.0

    # "background": ordinary extraction runs after the reply on a worker thread.
    # "sync": extraction completes before the turn returns (deterministic eval).
    extraction_mode: str = "background"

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
