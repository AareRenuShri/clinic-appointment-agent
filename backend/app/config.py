from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Clinic Appointment Agent"
    environment: str = "development"
    database_url: str = "sqlite:///./clinic.db"

    jwt_secret: str = "dev-secret-change-in-production-use-32-bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 120

    llm_provider: str = "auto"  # "auto" | "openai" | "demo"
    embedding_provider: str = "auto"  # "auto" | "openai" | "multilingual" | "local"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    multilingual_embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://localhost"


@lru_cache
def get_settings() -> Settings:
    return Settings()
