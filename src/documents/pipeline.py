import logging
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, Document

from src.config import config
from src.documents.hash import FileHasher

logger = logging.getLogger(__name__)


class DocumentLoadingPipeline:
    @classmethod
    def run(cls) -> list[Document]:
        reader = SimpleDirectoryReader(
            input_dir=config.DOCS_DIR_PATH,
            filename_as_id=True,
            recursive=True,
            required_exts=[config.DOCS_EXTENSION],
        )
        docs = reader.load_data()
        for doc in docs:
            sha_hash = FileHasher.hash(Path(doc.metadata["file_path"]))
            doc.metadata[config.HASH_FIELD_NAME] = sha_hash
            logger.debug(f"Loaded document {doc.doc_id} with hash {sha_hash}")
        return docs
