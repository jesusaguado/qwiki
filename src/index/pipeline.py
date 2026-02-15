from llama_index.core.indices.base import BaseIndex

from config import config
from documents.pipeline import DocumentLoadingPipeline
from bootstrap import IndexBootstrappingPipeline
from recreate import IndexRecreationPipeline


class IndexBuildingPipeline:
    def run(self) -> BaseIndex:
        if self._can_build_from_persisted_artifacts():
            return IndexRecreationPipeline().run()
        else:
            docs = DocumentLoadingPipeline.run()
            return IndexBootstrappingPipeline().run(docs)

    @staticmethod
    def _can_build_from_persisted_artifacts() -> bool:
        return config.INDEX_DIR.exists()
