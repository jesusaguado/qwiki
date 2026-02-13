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

    def __init__(self) -> None:
        load_environment_files()
        self.OLLAMA_HOST = os.environ["OLLAMA_HOST"]
        self.OLLAMA_PORT = os.environ["OLLAMA_PORT"]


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
