"""Factory functions for building LlamaIndex components."""

import logging
from typing import Callable

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding

from qwiki.config.loaders import load_config
from qwiki.config.registry import get_model_info
from qwiki.embeddings.progress import ProgressTrackingEmbedding

logger = logging.getLogger(__name__)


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

    chunk_size = int(model_info.context_length * 0.8)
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


def build_progress_tracking_embedding(
    total_nodes: int,
    progress_callback: Callable[[int, int], None] | None = None,
) -> BaseEmbedding:
    """Build embedding model with progress tracking.

    Args:
        total_nodes: Total number of nodes that will be embedded
        progress_callback: Function(current, total) called after each embedding

    Returns:
        Progress-tracking wrapper around the configured embedding model
    """
    base_model = build_ollama_embedding_model()
    return ProgressTrackingEmbedding(
        base_model=base_model,
        total_nodes=total_nodes,
        progress_callback=progress_callback,
    )
