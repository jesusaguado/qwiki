"""Configuration management for qwiki.

Supports multiple configuration sources with priority chain:
1. CLI flags (highest priority)
2. Config file (~/.config/qwiki/config.yaml)
3. .env.local (dev environment)
4. Built-in defaults (lowest priority)
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from platformdirs import user_config_dir
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# Legacy .env file paths (for backward compatibility)
ENV_FILE = Path(__file__).parent.parent / ".env"
ENV_FILE_OVERRIDE = Path(__file__).parent.parent / ".env.local"

# XDG-compliant config path
CONFIG_DIR = Path(user_config_dir("qwiki"))
CONFIG_FILE = CONFIG_DIR / "config.yaml"


# ============================================================================
# EMBEDDING MODEL REGISTRY
# ============================================================================

class EmbeddingModelInfo(BaseModel):
    """Metadata for a supported embedding model."""
    dimension: int
    description: str
    ram_usage: str
    performance: str
    context_length: int = 2048


SUPPORTED_MODELS: Dict[str, EmbeddingModelInfo] = {
    "all-minilm": EmbeddingModelInfo(
        dimension=384,
        description="Lightweight and fast",
        ram_usage="~100MB",
        performance="good",
        context_length=512,
    ),
    "nomic-embed-text": EmbeddingModelInfo(
        dimension=768,
        description="Balanced performance and quality (recommended)",
        ram_usage="~500MB",
        performance="very good",
        context_length=8192,
    ),
    "mxbai-embed-large": EmbeddingModelInfo(
        dimension=1024,
        description="Best quality, higher resource usage",
        ram_usage="~2GB",
        performance="excellent",
        context_length=512,
    ),
}


def get_model_dimension(model_name: str) -> int:
    """Get embedding dimension for a model."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported embedding model: {model_name}. "
            f"Supported models: {', '.join(SUPPORTED_MODELS.keys())}"
        )
    return SUPPORTED_MODELS[model_name].dimension


def get_model_info(model_name: str) -> EmbeddingModelInfo:
    """Get full info for a model."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported embedding model: {model_name}. "
            f"Supported models: {', '.join(SUPPORTED_MODELS.keys())}"
        )
    return SUPPORTED_MODELS[model_name]


# ============================================================================
# CONFIGURATION MODEL
# ============================================================================

class QwikiConfig(BaseModel):
    """qwiki configuration with validation."""

    # Embedding settings
    embedding_model: str = Field(default="nomic-embed-text")

    # Database settings
    database_url: Optional[str] = Field(default=None)
    db_host: str = Field(default="localhost")
    db_port: int = Field(default=5432)
    db_name: str = Field(default="postgres")
    db_user: str = Field(default="postgres")
    db_password: str = Field(default="password")

    # Ollama settings
    ollama_host: str = Field(default="localhost")
    ollama_port: int = Field(default=11434)

    # Document settings
    docs_directory: Optional[str] = Field(default=None)
    docs_extension: str = Field(default=".md")

    # Storage settings
    index_dir: Optional[str] = Field(default=None)

    # Internal settings (LlamaIndex table names)
    embeddings_table: str = Field(default="embeddings")
    docstore_table: str = Field(default="docstore")
    kvstore_table: str = Field(default="kv_store")
    hash_field_name: str = Field(default="hash_sha256")

    @field_validator("embedding_model")
    @classmethod
    def validate_embedding_model(cls, v: str) -> str:
        """Validate that the embedding model is supported."""
        if v not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported embedding model: {v}. "
                f"Supported models: {', '.join(SUPPORTED_MODELS.keys())}"
            )
        return v

    @property
    def embedding_dimension(self) -> int:
        """Get the embedding dimension for the configured model."""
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
            # Default to ~/.cache/qwiki/
            from platformdirs import user_cache_dir
            return Path(user_cache_dir("qwiki")) / ".storage"
        return Path(self.index_dir).expanduser()


# ============================================================================
# CONFIGURATION LOADING
# ============================================================================

def is_dev_environment() -> bool:
    """Check if running in development environment."""
    project_root = Path(__file__).parent.parent

    # Check if .git directory exists
    if (project_root / ".git").exists():
        return True

    # Check if installed in editable mode
    # When installed with pip install -e, the package is symlinked
    try:
        import qwiki
        qwiki_path = Path(qwiki.__file__).parent
        # If qwiki path is inside a git repo, it's editable
        if (qwiki_path.parent / ".git").exists():
            return True
    except Exception:
        pass

    return False


def load_from_env_file() -> Dict[str, Any]:
    """Load configuration from .env files (dev environment only)."""
    config_dict = {}

    # Load .env.local if it exists (takes precedence)
    if ENV_FILE_OVERRIDE.exists():
        load_dotenv(ENV_FILE_OVERRIDE.resolve())
        logger.info(f"Loaded .env.local from {ENV_FILE_OVERRIDE.resolve()}")
    elif ENV_FILE.exists():
        load_dotenv(ENV_FILE.resolve())
        logger.info(f"Loaded .env from {ENV_FILE.resolve()}")
    else:
        return config_dict

    # Map environment variables to config keys
    env_mapping = {
        "EMBEDDING_MODEL": "embedding_model",
        "POSTGRES_HOST": "db_host",
        "POSTGRES_PORT": "db_port",
        "POSTGRES_DB": "db_name",
        "POSTGRES_USER": "db_user",
        "POSTGRES_PASSWORD": "db_password",
        "OLLAMA_HOST": "ollama_host",
        "OLLAMA_PORT": "ollama_port",
        "DOCUMENTATION_DIRECTORY": "docs_directory",
        "DOCUMENTATION_EXTENSION": "docs_extension",
        "INDEX_DIR": "index_dir",
        "EMBEDDINGS_TABLE": "embeddings_table",
        "DOCSTORE_TABLE": "docstore_table",
        "KVSTORE_TABLE": "kvstore_table",
        "HASH_FIELD_NAME": "hash_field_name",
    }

    for env_key, config_key in env_mapping.items():
        value = os.getenv(env_key)
        if value is not None:
            config_dict[config_key] = value

    return config_dict


def load_from_yaml_file() -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if not CONFIG_FILE.exists():
        return {}

    try:
        with open(CONFIG_FILE, "r") as f:
            data = yaml.safe_load(f) or {}

        # Flatten nested YAML structure to match config model
        config_dict = {}

        if "embedding" in data:
            if "model" in data["embedding"]:
                config_dict["embedding_model"] = data["embedding"]["model"]

        if "database" in data:
            db = data["database"]
            if "url" in db:
                config_dict["database_url"] = db["url"]
            if "host" in db:
                config_dict["db_host"] = db["host"]
            if "port" in db:
                config_dict["db_port"] = db["port"]
            if "name" in db:
                config_dict["db_name"] = db["name"]
            if "user" in db:
                config_dict["db_user"] = db["user"]
            if "password" in db:
                config_dict["db_password"] = db["password"]

        if "ollama" in data:
            ollama = data["ollama"]
            if "host" in ollama:
                config_dict["ollama_host"] = ollama["host"]
            if "port" in ollama:
                config_dict["ollama_port"] = ollama["port"]

        if "documents" in data:
            docs = data["documents"]
            if "directory" in docs:
                config_dict["docs_directory"] = docs["directory"]
            if "extension" in docs:
                config_dict["docs_extension"] = docs["extension"]

        if "storage" in data:
            storage = data["storage"]
            if "index_dir" in storage:
                config_dict["index_dir"] = storage["index_dir"]

        logger.info(f"Loaded config from {CONFIG_FILE}")
        return config_dict

    except Exception as e:
        logger.warning(f"Failed to load config from {CONFIG_FILE}: {e}")
        return {}


def save_to_yaml_file(config_dict: Dict[str, Any]) -> None:
    """Save configuration to YAML file."""
    # Ensure config directory exists
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    # Build nested YAML structure
    yaml_data = {
        "version": "1.0",
        "embedding": {
            "model": config_dict.get("embedding_model", "nomic-embed-text"),
        },
        "database": {
            "host": config_dict.get("db_host", "localhost"),
            "port": config_dict.get("db_port", 5432),
            "name": config_dict.get("db_name", "postgres"),
            "user": config_dict.get("db_user", "postgres"),
            "password": config_dict.get("db_password", "password"),
        },
        "ollama": {
            "host": config_dict.get("ollama_host", "localhost"),
            "port": config_dict.get("ollama_port", 11434),
        },
    }

    # Add optional fields
    if "docs_directory" in config_dict:
        yaml_data["documents"] = {
            "directory": config_dict["docs_directory"],
            "extension": config_dict.get("docs_extension", ".md"),
        }

    if "index_dir" in config_dict:
        yaml_data["storage"] = {
            "index_dir": config_dict["index_dir"],
        }

    with open(CONFIG_FILE, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Saved config to {CONFIG_FILE}")


def load_config(overrides: Optional[Dict[str, Any]] = None) -> QwikiConfig:
    """Load configuration with priority chain.

    Priority (highest to lowest):
    1. overrides parameter (CLI flags)
    2. YAML config file
    3. .env files (dev environment only)
    4. Built-in defaults
    """
    config_dict = {}

    # Layer 1: Built-in defaults (implicit in QwikiConfig)

    # Layer 2: .env files (dev environment only)
    if is_dev_environment():
        env_config = load_from_env_file()
        config_dict.update(env_config)

    # Layer 3: YAML config file
    yaml_config = load_from_yaml_file()
    config_dict.update(yaml_config)

    # Layer 4: CLI overrides
    if overrides:
        config_dict.update(overrides)

    return QwikiConfig(**config_dict)


# ============================================================================
# LEGACY COMPATIBILITY LAYER
# ============================================================================

class Config:
    """Legacy config class for backward compatibility.

    This maintains the same interface as the old Config class
    so existing code doesn't break.
    """

    def __init__(self) -> None:
        self._config = load_config()

    @property
    def OLLAMA_HOST(self) -> str:
        return self._config.ollama_host

    @property
    def OLLAMA_PORT(self) -> str:
        return str(self._config.ollama_port)

    @property
    def EMBEDDING_MODEL(self) -> str:
        return self._config.embedding_model

    @property
    def DB_USER(self) -> str:
        return self._config.db_user

    @property
    def DB_PASSWORD(self) -> str:
        return self._config.db_password

    @property
    def DB_HOST(self) -> str:
        return self._config.db_host

    @property
    def DB_PORT(self) -> str:
        return str(self._config.db_port)

    @property
    def DB_NAME(self) -> str:
        return self._config.db_name

    @property
    def EMBEDDINGS_TABLE(self) -> str:
        return self._config.embeddings_table

    @property
    def EMBEDDINGS_DIM(self) -> int:
        return self._config.embedding_dimension

    @property
    def DOCS_DIR_PATH(self) -> Path:
        return self._config.docs_dir_path

    @property
    def DOCS_EXTENSION(self) -> str:
        return self._config.docs_extension

    @property
    def INDEX_DIR(self) -> Path:
        return self._config.index_dir_path

    @property
    def HASH_FIELD_NAME(self) -> str:
        return self._config.hash_field_name

    # Add backward-compatible properties
    @property
    def KVSTORE_TABLE(self) -> str:
        return self._config.kvstore_table

    @property
    def DOCSTORE_TABLE(self) -> str:
        return self._config.docstore_table


# Global singleton for backward compatibility
config = Config()


def build_ollama_embedding_model() -> BaseEmbedding:
    """Build Ollama embedding model from config."""
    cfg = load_config()
    model = OllamaEmbedding(
        model_name=cfg.embedding_model,
        base_url=cfg.ollama_url
    )
    return model


def build_node_parser() -> SentenceSplitter:
    """Build node parser configured for the embedding model's context length.

    Uses 80% of the model's context length as chunk size to provide safety margin.
    Sets overlap to 20% of chunk size to maintain context continuity.
    """
    cfg = load_config()
    model_info = get_model_info(cfg.embedding_model)

    # Use 80% of context length for safety margin
    chunk_size = int(model_info.context_length * 0.8)

    # Set overlap to 20% of chunk size
    chunk_overlap = int(chunk_size * 0.2)

    logger.info(
        f"Configuring node parser for {cfg.embedding_model}: "
        f"chunk_size={chunk_size} (80% of {model_info.context_length}), "
        f"chunk_overlap={chunk_overlap}"
    )

    return SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# Initialize LlamaIndex global settings
Settings.embed_model = build_ollama_embedding_model()
Settings.node_parser = build_node_parser()
