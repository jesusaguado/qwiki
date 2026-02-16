"""Progress tracking wrapper for embedding models."""

import logging
from typing import Callable

from llama_index.core.base.embeddings.base import BaseEmbedding

logger = logging.getLogger(__name__)


class ProgressTrackingEmbedding(BaseEmbedding):
    """Wrapper for embedding models that tracks and reports progress.

    This wrapper intercepts embedding generation calls to track how many
    embeddings have been generated out of a known total, enabling progress
    display for long-running indexing operations.

    Args:
        base_model: The actual embedding model to wrap
        total_nodes: Total number of nodes that will be embedded
        progress_callback: Function(current, total) called after each embedding
    """

    def __init__(
        self,
        base_model: BaseEmbedding,
        total_nodes: int,
        progress_callback: Callable[[int, int], None] | None = None,
    ):
        # Initialize parent with base model's configuration
        super().__init__(
            model_name=base_model.model_name,
            embed_batch_size=base_model.embed_batch_size,
        )
        self._base_model = base_model
        self._total_nodes = total_nodes
        self._progress_callback = progress_callback
        self._current_count = 0

    def _get_query_embedding(self, query: str) -> list[float]:
        """Get embedding for a query (no progress tracking for queries)."""
        return self._base_model._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        """Get embedding for a single text and track progress."""
        embedding = self._base_model._get_text_embedding(text)
        self._increment_progress(1)
        return embedding

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Get embeddings for multiple texts and track progress."""
        embeddings = self._base_model._get_text_embeddings(texts)
        self._increment_progress(len(texts))
        return embeddings

    def _increment_progress(self, count: int) -> None:
        """Increment progress counter and invoke callback."""
        self._current_count += count
        if self._progress_callback:
            try:
                self._progress_callback(self._current_count, self._total_nodes)
            except Exception as e:
                # Don't let callback errors break embedding generation
                logger.warning(f"Progress callback error: {e}")

    async def _aget_query_embedding(self, query: str) -> list[float]:
        """Async version of query embedding (delegates to sync)."""
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        """Async version of text embedding (delegates to sync)."""
        return self._get_text_embedding(text)
