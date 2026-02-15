"""Configuration persistence to YAML files."""

import logging
from typing import Any, Dict

import yaml

from qwiki.config.loaders import CONFIG_DIR, CONFIG_FILE

logger = logging.getLogger(__name__)


def save_to_yaml_file(config_dict: Dict[str, Any]) -> None:
    """Save configuration to YAML file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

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
