"""Configuration loading from multiple sources."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from platformdirs import user_config_dir

from qwiki.config.models import QwikiConfig

logger = logging.getLogger(__name__)

ENV_FILE = Path(__file__).parent.parent.parent / ".env"
ENV_FILE_OVERRIDE = Path(__file__).parent.parent.parent / ".env.local"

CONFIG_DIR = Path(user_config_dir("qwiki"))
CONFIG_FILE = CONFIG_DIR / "config.yaml"


def is_dev_environment() -> bool:
    """Check if running in development environment."""
    project_root = Path(__file__).parent.parent.parent

    if (project_root / ".git").exists():
        return True

    try:
        import qwiki
        qwiki_path = Path(qwiki.__file__).parent
        if (qwiki_path.parent / ".git").exists():
            return True
    except Exception:
        pass

    return False


def load_from_env_file() -> Dict[str, Any]:
    """Load configuration from .env files (dev environment only)."""
    config_dict = {}

    if ENV_FILE_OVERRIDE.exists():
        load_dotenv(ENV_FILE_OVERRIDE.resolve())
        logger.info(f"Loaded .env.local from {ENV_FILE_OVERRIDE.resolve()}")
    elif ENV_FILE.exists():
        load_dotenv(ENV_FILE.resolve())
        logger.info(f"Loaded .env from {ENV_FILE.resolve()}")
    else:
        return config_dict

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


def load_config(overrides: Optional[Dict[str, Any]] = None) -> QwikiConfig:
    """Load configuration with priority chain.

    Priority (highest to lowest):
    1. overrides parameter (CLI flags)
    2. YAML config file
    3. .env files (dev environment only)
    4. Built-in defaults
    """
    config_dict = {}

    if is_dev_environment():
        env_config = load_from_env_file()
        config_dict.update(env_config)

    yaml_config = load_from_yaml_file()
    config_dict.update(yaml_config)

    if overrides:
        config_dict.update(overrides)

    return QwikiConfig(**config_dict)
