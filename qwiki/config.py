import os
import logging
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.ollama import OllamaEmbedding

ENV_FILE = Path(__file__).parent.parent / ".env"
ENV_FILE_OVERRIDE = Path(__file__).parent.parent / ".env.local"

logger = logging.getLogger(__name__)


class Config:
    OLLAMA_HOST: str
    OLLAMA_PORT: str
    EMBEDDING_MODEL: str
    DB_USER: str
    DB_PASSWORD: str
    DB_HOST: str
    DB_PORT: str
    DB_NAME: str
    EMBEDDINGS_TABLE: str
    EMBEDDINGS_DIM: int
    DOCS_DIR_PATH: Path
    DOCS_EXTENSION: str
    INDEX_DIR: Path
    HASH_FIELD_NAME: str

    def __init__(self) -> None:
        load_environment_files()
        self.OLLAMA_HOST = os.environ["OLLAMA_HOST"]
        self.OLLAMA_PORT = os.environ["OLLAMA_PORT"]
        self.EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
        self.DB_USER = os.environ["POSTGRES_USER"]
        self.DB_PASSWORD = os.environ["POSTGRES_PASSWORD"]
        self.DB_HOST = os.environ["POSTGRES_HOST"]
        self.DB_PORT = os.environ["POSTGRES_PORT"]
        self.DB_NAME = os.environ["POSTGRES_DB"]
        self.EMBEDDINGS_TABLE = os.environ["EMBEDDINGS_TABLE"]
        self.KVSTORE_TABLE = os.environ["KVSTORE_TABLE"]
        self.DOCSTORE_TABLE = os.environ["DOCSTORE_TABLE"]
        self.EMBEDDINGS_DIM = int(os.environ["EMBEDDINGS_DIM"])
        self.DOCS_DIR_PATH = self.setup_dir()
        self.DOCS_EXTENSION = os.environ["DOCUMENTATION_EXTENSION"]
        self.INDEX_DIR = self.setup_index_dir()
        self.HASH_FIELD_NAME = os.getenv("HASH_FIELD_NAME", "hash_sha256")

    @staticmethod
    def setup_dir() -> Path:
        docs_dir_str = os.environ["DOCUMENTATION_DIRECTORY"]
        if not docs_dir_str:
            raise ValueError("Empty DOCUMENTATION_DIRECTORY env var")
        path = Path(docs_dir_str)
        if not path.exists() or not path.is_dir():
            raise NotADirectoryError(str(path.resolve()))
        return path

    @staticmethod
    def setup_index_dir() -> Path:
        index_dir_str = os.environ["INDEX_DIR"]
        if not index_dir_str:
            raise ValueError("Empty INDEX_DIR env var")
        path = Path(index_dir_str)
        return path


def load_environment_files() -> None:
    """Loads environment variables from files"""
    if ENV_FILE_OVERRIDE.exists():
        load_dotenv(ENV_FILE_OVERRIDE.resolve())
        logger.info(f"Loaded custom env file from {ENV_FILE_OVERRIDE.resolve()}")
    elif ENV_FILE.exists():
        load_dotenv(ENV_FILE.resolve())
        logger.warning(f"Loaded template env file from {ENV_FILE.resolve()}")
    else:
        raise FileNotFoundError("No env file sourced for environment variables!")


config = Config()


def build_ollama_embedding_model() -> BaseEmbedding:
    ollama_url = f"http://{config.OLLAMA_HOST}:{config.OLLAMA_PORT}"
    model = OllamaEmbedding(model_name=config.EMBEDDING_MODEL, base_url=ollama_url)
    return model


Settings.embed_model = build_ollama_embedding_model()
