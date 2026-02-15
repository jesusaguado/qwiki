import logging

from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.config import config
from src.storage.vector_store import create_vector_store

logger = logging.getLogger(__name__)


class IndexService:
    @staticmethod
    def create(documents: list[Document]) -> VectorStoreIndex:
        """Creates new index from documents"""
        vs = create_vector_store()
        ds = SimpleDocumentStore()
        sc = StorageContext.from_defaults(
            docstore=ds,
            vector_store=vs,
        )
        ix = VectorStoreIndex.from_documents(
            documents,
            storage_context=sc,
        )
        logger.info("Index created")
        sc.persist(persist_dir=config.INDEX_DIR)
        logger.info("Index persisted")
        return ix

    def load(self) -> VectorStoreIndex:
        """Loads existing index"""
        pass

    def exists(self) -> bool:
        """Check if index exists"""
        pass

    def get_indexed_documents(self) -> dict[str, str]:
        """Gets doc_id to hash mapping"""
        pass
