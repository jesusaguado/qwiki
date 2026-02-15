import logging
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader

from qwiki.config import config
from qwiki.documents.hash import FileHasher

logger = logging.getLogger(__name__)


def load_documents() -> list[Document]:
    reader = SimpleDirectoryReader(
        input_dir=config.DOCS_DIR_PATH,
        filename_as_id=True,
        recursive=True,
        required_exts=[config.DOCS_EXTENSION],
        exclude_hidden=False,
    )
    docs = reader.load_data()
    for doc in docs:
        sha_hash = FileHasher.hash(Path(doc.metadata["file_path"]))
        doc.metadata[config.HASH_FIELD_NAME] = sha_hash
        logger.debug(f"Loaded document {doc.doc_id} with hash {sha_hash}")
    return docs
