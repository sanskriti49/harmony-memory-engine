import re
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    app_name: str = "harmony-memory"
    app_env: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    # A local SQLite file, or a hosted Postgres address (postgresql://...), which also holds the chat checkpoints.
    database_url: str = "sqlite:///./data/harmony_memory.db"
    checkpoint_db_path: str = "./data/graph_checkpoints.db"
    embedding_model: str = "all-MiniLM-L6-v2"

    llm_provider: Literal["groq", "gemini", "openai", "anthropic", "openrouter", "mistral", "deepseek", "xai", "cerebras",
                          "openai_compatible", "ollama", "local", "mock"] = "local"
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
    llm_max_retry_wait_s: float = Field(default=5.0, ge=0, le=60)

    extraction_mode: Literal["background", "sync"] = "background"
    # Domain names this server is reached by, comma separated. localhost and plain IP addresses always work.
    allowed_hosts: str = ""
    # Who may connect a model from the UI: loopback clients only, anyone who can reach the server, or nobody.
    model_settings_access: Literal["loopback", "any", "off"] = "loopback"

    # A public demo: each visitor gets a private workspace, and nothing is kept.
    demo_mode: bool = False
    demo_chats_per_day: int = Field(default=1000, ge=1)
    demo_folder: str = Field(default="", exclude=True)  # set while the demo runs
    # Adds sign-up to the public demo. Accounts live in DATABASE_URL, so it must survive a restart.
    # Left unset, a demo with a hosted database has accounts and any other server doesn't.
    accounts: Optional[bool] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("database_url", mode="before")
    @classmethod
    def tidy_database_url(cls, value: str) -> str:
        """Database websites often offer a whole command to copy (psql 'postgresql://...'), so find the address in it."""
        address = re.search(r"postgres(?:ql)?://[^\s'\"]+", str(value))
        return address[0] if address else str(value).strip() or cls.model_fields["database_url"].default

    @field_validator("accounts", mode="before")
    @classmethod
    def blank_means_unset(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def accounts_need_separate_workspaces(self) -> "Settings":
        if self.accounts is None:
            self.accounts = self.demo_mode and self.hosted_database
        self.demo_mode = self.demo_mode or self.accounts
        return self

    @property
    def hosted_database(self) -> bool:
        return self.database_url.startswith(("postgres://", "postgresql://"))

    @property
    def sqlite_path(self) -> str:
        prefix = "sqlite:///"
        return self.database_url[len(prefix):] if self.database_url.startswith(prefix) else self.database_url


settings = Settings()
