import logging
from pathlib import Path

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.storage.docstore import SimpleDocumentStore
from sqlalchemy import create_engine, inspect, text

from qwiki.config import load_config
from qwiki.storage.vector_store import (
    create_vector_store,
    query_vector_store_doc_hash_map,
)

logger = logging.getLogger(__name__)


class IndexService:
    @staticmethod
    def create(documents: list[Document]) -> BaseIndex:
        """Creates new index from documents"""
        cfg = load_config()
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
        sc.persist(persist_dir=cfg.index_dir_path)
        logger.info("Index persisted")
        return ix

    @staticmethod
    def load() -> BaseIndex:
        """Loads existing index"""
        cfg = load_config()
        vs = create_vector_store()
        ds = SimpleDocumentStore.from_persist_dir(persist_dir=cfg.index_dir_path)
        sc = StorageContext.from_defaults(
            vector_store=vs, persist_dir=cfg.index_dir_path, docstore=ds
        )
        ix = load_index_from_storage(sc)
        logger.info("Index loaded from storage (using PGVectorStore)")
        return ix

    @staticmethod
    def exists() -> bool:
        """Check if index exists"""
        cfg = load_config()
        index_store_file = Path(cfg.index_dir_path) / "index_store.json"
        if not index_store_file.exists():
            logger.debug("Index does not exist: no index_store.json")
            return False

        try:
            db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
            engine = create_engine(db_url)
            table_name = f"data_{cfg.embeddings_table}"

            inspector = inspect(engine)
            if table_name not in inspector.get_table_names():
                logger.debug(f"Index does not exist: table {table_name} not found")
                return False

            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                count = result.scalar()

                if count == 0:
                    logger.debug(f"Index exists but is empty: {table_name} has 0 rows")
                    return False

            logger.debug(f"Index exists: {count} embeddings in {table_name}")
            return True

        except Exception as e:
            logger.debug(f"Index does not exist: DB check failed - {e}")
            return False

    @staticmethod
    def get_indexed_documents() -> dict[str, str]:
        """Gets doc_id to hash mapping"""
        return query_vector_store_doc_hash_map()
