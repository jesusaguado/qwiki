from src.documents.load import load_documents
from src.index.service import IndexService


class CreateIndexPipelineError(Exception):
    pass


class CreateIndexPipeline:
    @staticmethod
    def run() -> None:
        if IndexService.exists():
            raise CreateIndexPipelineError(
                "Index already exist. Reset index, or refresh it."
            )
        documents = load_documents()
        IndexService.create(documents)
