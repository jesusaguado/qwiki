"""Configuration data models."""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class EmbeddingModelInfo(BaseModel):
    """Metadata for a supported embedding model."""
    dimension: int
    description: str
    ram_usage: str
    performance: str
    context_length: int = 2048


class QwikiConfig(BaseModel):
    """qwiki configuration with validation."""

    embedding_model: str = Field(default="nomic-embed-text")

    database_url: Optional[str] = Field(default=None)
    db_host: str = Field(default="localhost")
    db_port: int = Field(default=5432)
    db_name: str = Field(default="postgres")
    db_user: str = Field(default="postgres")
    db_password: str = Field(default="password")

    ollama_host: str = Field(default="localhost")
    ollama_port: int = Field(default=11434)

    docs_directory: Optional[str] = Field(default=None)
    docs_extension: str = Field(default=".md")

    index_dir: Optional[str] = Field(default=None)

    embeddings_table: str = Field(default="embeddings")
    docstore_table: str = Field(default="docstore")
    kvstore_table: str = Field(default="kv_store")
    hash_field_name: str = Field(default="hash_sha256")

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, v: str) -> str:
        """Validate that the embedding model is supported."""
        from qwiki.config.registry import SUPPORTED_MODELS

        if v not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported embedding model: {v}. "
                f"Supported models: {', '.join(SUPPORTED_MODELS.keys())}"
            )
        return v

    @property
    def embedding_dimension(self) -> int:
        """Get the embedding dimension for the configured model."""
        from qwiki.config.registry import get_model_dimension
        return get_model_dimension(self.embedding_model)

    @property
    def postgres_url(self) -> str:
        """Build PostgreSQL connection URL."""
        if self.database_url:
            return self.database_url
        return f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"

    @property
    def ollama_url(self) -> str:
        """Build Ollama base URL."""
        return f"http://{self.ollama_host}:{self.ollama_port}"

    @property
    def docs_dir_path(self) -> Path:
        """Get documents directory as Path."""
        if not self.docs_directory:
            raise ValueError("docs_directory is not set")
        path = Path(self.docs_directory).expanduser()
        if not path.exists():
            raise NotADirectoryError(f"Documents directory does not exist: {path}")
        return path

    @property
    def index_dir_path(self) -> Path:
        """Get index directory as Path."""
        if not self.index_dir:
            from platformdirs import user_cache_dir
            return Path(user_cache_dir("qwiki")) / ".storage"
        return Path(self.index_dir).expanduser()
