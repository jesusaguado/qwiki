import logging

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.indices.base import BaseIndex
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.config import config
from src.storage.vector_store import create_vector_store
from src.vector_store.pipeline import VectorStoreBuildingPipeline

logger = logging.getLogger(__name__)


class IndexBootstrappingPipeline:
    """For first time building of the index"""

    @classmethod
    def run(cls, docs: list[Document]) -> BaseIndex:
        vs = create_vector_store()
        ds = SimpleDocumentStore()
        sc = StorageContext.from_defaults(
            docstore=ds,
            vector_store=vs,
        )
        ix = VectorStoreIndex.from_documents(
            docs,
            storage_context=sc,
        )
        logging.info("Index created")
        sc.persist(persist_dir=config.INDEX_DIR)
        logging.info(f"Docstore persisted at {config.INDEX_DIR}")
        return ix
