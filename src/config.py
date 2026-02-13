import os
import logging
from pathlib import Path
from dotenv import load_dotenv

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
        self.EMBEDDINGS_DIM = int(os.environ["EMBEDDINGS_DIM"])
        self.DOCS_DIR_PATH = self.setup_dir()

    def setup_dir(self) -> Path:
        docs_dir_str = os.environ["DOCUMENTATION_DIRECTORY"]
        if not docs_dir_str:
            raise ValueError("Empty DOCUMENTATION_DIRECTORY env var")
        path = Path(docs_dir_str)
        if not path.exists() or not path.is_dir():
            raise NotADirectoryError(str(path.resolve()))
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
