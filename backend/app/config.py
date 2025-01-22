from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    chunk_size: int = 512
    chunk_overlap: int = 64
    max_context_chunks: int = 5
    similarity_threshold: float = 0.7
    upload_dir: str = str(Path(__file__).parent.parent / "uploads")
    index_dir: str = str(Path(__file__).parent.parent / "indices")

    class Config:
        env_file = ".env"


settings = Settings()
