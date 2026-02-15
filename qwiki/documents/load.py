import logging
from pathlib import Path

from llama_index.core import Document, SimpleDirectoryReader

from qwiki.config import load_config
from qwiki.documents.hash import FileHasher

logger = logging.getLogger(__name__)


def load_documents() -> list[Document]:
    cfg = load_config()
    reader = SimpleDirectoryReader(
        input_dir=cfg.docs_dir_path,
        filename_as_id=True,
        recursive=True,
        required_exts=[cfg.docs_extension],
        exclude_hidden=False,
    )
    docs = reader.load_data()
    for doc in docs:
        sha_hash = FileHasher.hash(Path(doc.metadata["file_path"]))
        doc.metadata[cfg.hash_field_name] = sha_hash
        logger.debug(f"Loaded document {doc.doc_id} with hash {sha_hash}")
    return docs
