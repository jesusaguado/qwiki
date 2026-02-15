from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.indices.base import BaseIndex

from config import config
from vector_store_builder import VectorStoreBuilder


class IndexBootstrappingPipeline:
    """For first time building of the index"""

    @classmethod
    def run(cls, docs: list[Document]) -> BaseIndex:
        vs = VectorStoreBuilder.run()
        sc = StorageContext.from_defaults(vector_store=vs)
        ix = VectorStoreIndex.from_documents(
            docs,
            storage_context=sc,
        )
        sc.persist(persist_dir=config.INDEX_DIR)
        return ix
