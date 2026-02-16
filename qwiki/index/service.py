import logging
from pathlib import Path
from typing import Callable

from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.storage.docstore import SimpleDocumentStore
from sqlalchemy import create_engine, inspect, text

from qwiki.config import load_config
from qwiki.config.factories import build_progress_tracking_embedding
from qwiki.storage.vector_store import (
    create_vector_store,
    query_vector_store_doc_hash_map,
)

logger = logging.getLogger(__name__)


class IndexService:
    @staticmethod
    def create(
        documents: list[Document],
        embedding_progress_callback: Callable[[int, int], None] | None = None,
        chunking_callback: Callable[[int], None] | None = None,
    ) -> BaseIndex:
        """Creates new index from documents.

        Args:
            documents: Documents to index
            embedding_progress_callback: Optional callback(current, total) for embedding progress
            chunking_callback: Optional callback(total_nodes) called after chunking

        Returns:
            Created index
        """
        cfg = load_config()
        vs = create_vector_store()
        ds = SimpleDocumentStore()
        sc = StorageContext.from_defaults(
            docstore=ds,
            vector_store=vs,
        )

        # Pre-chunk documents to get total node count for progress tracking
        node_parser = Settings.node_parser
        nodes = node_parser.get_nodes_from_documents(documents)
        total_nodes = len(nodes)

        logger.info(f"Chunked {len(documents)} documents into {total_nodes} nodes")

        # Notify about chunking completion
        if chunking_callback:
            chunking_callback(total_nodes)

        # Set up progress tracking if callback provided
        if embedding_progress_callback:
            # Temporarily replace embed_model with progress-tracking wrapper
            original_embed_model = Settings.embed_model
            Settings.embed_model = build_progress_tracking_embedding(
                total_nodes=total_nodes,
                progress_callback=embedding_progress_callback,
            )

        try:
            # Use constructor with pre-chunked nodes instead of from_documents
            ix = VectorStoreIndex(
                nodes=nodes,
                storage_context=sc,
            )
            logger.info("Index created")
            sc.persist(persist_dir=cfg.index_dir_path)
            logger.info("Index persisted")
            return ix
        finally:
            # Restore original embed model if we replaced it
            if embedding_progress_callback:
                Settings.embed_model = original_embed_model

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
