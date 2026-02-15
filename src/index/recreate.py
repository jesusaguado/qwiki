from pathlib import Path

from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.indices.base import BaseIndex

from src.config import config
from src.domain.exceptions import NoIndexConfiguredError
from src.vector_store.pipeline import VectorStoreBuildingPipeline


class IndexRecreationPipeline:
    @classmethod
    def run(cls) -> BaseIndex:
        cls.check_docstore_exists()
        vs = VectorStoreBuildingPipeline().run()
        sc = StorageContext.from_defaults(vector_store=vs, persist_dir=config.INDEX_DIR)
        ix = load_index_from_storage(sc)
        return ix

    @staticmethod
    def check_docstore_exists() -> None:
        file = Path(config.INDEX_DIR) / "docstore.json"
        check = file.exists() and file.is_file()
        if not check:
            raise NoIndexConfiguredError(f"No docstore found at {config.INDEX_DIR}")
