"""Embedding model registry."""

from typing import Dict

from qwiki.config.models import EmbeddingModelInfo


SUPPORTED_MODELS: Dict[str, EmbeddingModelInfo] = {
    "qwen3-embedding:0.6b": EmbeddingModelInfo(
        dimension=1024,
        description="Small and efficient embedding model with large context",
        ram_usage="~600MB",
        performance="good",
        context_length=32768,  # Actual model architecture limit (qwen3.context_length)
    ),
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
        context_length=2048,  # Actual model architecture limit (nomic-bert.context_length)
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
