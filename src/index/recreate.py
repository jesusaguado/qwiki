from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.indices.base import BaseIndex

from config import config
from vector_store.pipeline import VectorStoreBuildingPipeline


class IndexRecreationPipeline:
    @staticmethod
    def run() -> BaseIndex:
        vs = VectorStoreBuildingPipeline().run()
        sc = StorageContext.from_defaults(vector_store=vs, persist_dir=config.INDEX_DIR)
        ix = load_index_from_storage(sc)
        return ix
