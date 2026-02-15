from qwiki.documents.load import load_documents
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService


class CreateIndexPipelineError(Exception):
    pass


class CreateIndexPipeline:
    @staticmethod
    def run() -> None:
        # Health checks: DB connection + Ollama service + model
        HealthChecker.check_for_create()

        if IndexService.exists():
            raise CreateIndexPipelineError(
                "Index already exist. Reset index, or refresh it."
            )
        documents = load_documents()
        IndexService.create(documents)
