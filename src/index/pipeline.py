from llama_index.core.indices.base import BaseIndex

from src.config import config
from src.documents.pipeline import DocumentLoadingPipeline
from src.index.bootstrap import IndexBootstrappingPipeline
from src.index.recreate import IndexRecreationPipeline


class IndexBuildingPipeline:
    @classmethod
    def run(cls) -> BaseIndex:
        if cls._can_build_from_persisted_artifacts():
            return IndexRecreationPipeline().run()
        else:
            docs = DocumentLoadingPipeline.run()
            return IndexBootstrappingPipeline().run(docs)

    @staticmethod
    def _can_build_from_persisted_artifacts() -> bool:
        return config.INDEX_DIR.exists()
