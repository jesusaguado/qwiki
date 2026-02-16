from typing import Callable

from qwiki.documents.load import load_documents
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService


class CreateIndexPipelineError(Exception):
    pass


class CreateIndexPipeline:
    @staticmethod
    def run(
        progress_callback: Callable[[int, int, str], None] | None = None,
        embedding_start_callback: Callable[[], None] | None = None,
    ) -> None:
        """Create index from documents.

        Args:
            progress_callback: Optional callback function(current, total, filepath) for progress updates
            embedding_start_callback: Optional callback called before embedding generation starts
        """
        # Health checks: DB connection + Ollama service + model
        HealthChecker.check_for_create()

        if IndexService.exists():
            raise CreateIndexPipelineError(
                "Index already exist. Reset index, or refresh it."
            )
        documents = load_documents(progress_callback=progress_callback)

        if embedding_start_callback:
            embedding_start_callback()

        IndexService.create(documents)
