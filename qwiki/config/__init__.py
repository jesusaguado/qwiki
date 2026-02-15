"""Configuration management for qwiki.

Supports multiple configuration sources with priority chain:
1. CLI flags (highest priority)
2. Config file (~/.config/qwiki/config.yaml)
3. .env.local (dev environment)
4. Built-in defaults (lowest priority)
"""

from qwiki.config.factories import build_node_parser, build_ollama_embedding_model
from qwiki.config.loaders import (
    CONFIG_DIR,
    CONFIG_FILE,
    ENV_FILE_OVERRIDE,
    is_dev_environment,
    load_config,
    load_from_env_file,
)
from qwiki.config.models import EmbeddingModelInfo, QwikiConfig
from qwiki.config.persistence import save_to_yaml_file
from qwiki.config.registry import (
    SUPPORTED_MODELS,
    get_model_dimension,
    get_model_info,
)

__all__ = [
    "QwikiConfig",
    "EmbeddingModelInfo",
    "SUPPORTED_MODELS",
    "get_model_dimension",
    "get_model_info",
    "load_config",
    "is_dev_environment",
    "save_to_yaml_file",
    "build_ollama_embedding_model",
    "build_node_parser",
    "CONFIG_DIR",
    "CONFIG_FILE",
    "ENV_FILE_OVERRIDE",
    "load_from_env_file",
]
