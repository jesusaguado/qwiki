from src.documents.pipeline import DocumentLoadingPipeline
from src.index.bootstrap import IndexBootstrappingPipeline


class CreateIndexPipeline:
    @staticmethod
    def run() -> None:
        # TODO: find out if there's already a docstore and raise error if so
        docs = DocumentLoadingPipeline.run()
        _ = IndexBootstrappingPipeline.run(docs)
        pass
