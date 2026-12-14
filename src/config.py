from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    google_api_key: str
    model_name: str = "gemini-2.5-flash"
    postgres_uri: str = "postgresql://postgres:postgres@localhost:5432/langgraph_jobs"

    # Execution Safeguards (Safeguard 1: recursion limit, Safeguard 2: timeout)
    graph_recursion_limit: int = 12
    llm_timeout_seconds: float = 20.0
    graph_timeout_seconds: float = 45.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
