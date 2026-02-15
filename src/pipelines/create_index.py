from src.documents.load import load_documents
from src.index.bootstrap import IndexBootstrappingPipeline


class CreateIndexPipeline:
    @staticmethod
    def run() -> None:
        # TODO: find out if there's already a docstore and raise error if so
        docs = load_documents()
        _ = IndexBootstrappingPipeline.run(docs)
        pass
