import logging

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.config import config
from src.storage.vector_store import (
    create_vector_store,
    query_vector_store_doc_hash_map,
)

logger = logging.getLogger(__name__)


class IndexService:
    @staticmethod
    def create(documents: list[Document]) -> BaseIndex:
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

    @staticmethod
    def load() -> BaseIndex:
        """Loads existing index"""
        vs = create_vector_store()
        ds = SimpleDocumentStore.from_persist_dir(persist_dir=config.INDEX_DIR)
        sc = StorageContext.from_defaults(
            vector_store=vs, persist_dir=config.INDEX_DIR, docstore=ds
        )
        ix = load_index_from_storage(sc)
        logger.info("Index loaded from storage (using PGVectorStore)")
        return ix

    def exists(self) -> bool:
        """Check if index exists"""
        pass

    @staticmethod
    def get_indexed_documents() -> dict[str, str]:
        """Gets doc_id to hash mapping"""
        return query_vector_store_doc_hash_map()
