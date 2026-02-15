import logging
from pathlib import Path

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.indices.base import BaseIndex
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.config import config
from src.domain.exceptions import NoIndexConfiguredError
from src.vector_store.pipeline import VectorStoreBuildingPipeline

logger = logging.getLogger(__name__)


class IndexRecreationPipeline:
    @classmethod
    def run(cls) -> BaseIndex:
        cls.check_docstore_exists()
        vs = VectorStoreBuildingPipeline().run()
        ds = SimpleDocumentStore.from_persist_dir(persist_dir=config.INDEX_DIR)
        sc = StorageContext.from_defaults(
            vector_store=vs, persist_dir=config.INDEX_DIR, docstore=ds
        )
        ix = load_index_from_storage(sc)
        # Note: When using PGVectorStore, docstore.json is empty (all data is in Postgres)
        # Actual document count is queried from the vector store when needed
        logger.info("Index loaded from storage (using PGVectorStore)")
        return ix

    @staticmethod
    def check_docstore_exists() -> None:
        file = Path(config.INDEX_DIR) / "docstore.json"
        check = file.exists() and file.is_file()
        if not check:
            raise NoIndexConfiguredError(f"No docstore found at {config.INDEX_DIR}")
