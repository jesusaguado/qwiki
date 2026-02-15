from src.documents.pipeline import DocumentLoadingPipeline
from src.index.bootstrap import IndexBootstrappingPipeline


class CreateIndexPipeline:
    @staticmethod
    def run() -> None:
        docs = DocumentLoadingPipeline.run()
        _ = IndexBootstrappingPipeline.run(docs)
        pass
