import logging
from pathlib import Path
from typing import Callable

from llama_index.core import Document, SimpleDirectoryReader

from qwiki.config import load_config
from qwiki.documents.hash import FileHasher

logger = logging.getLogger(__name__)


def load_documents(
    progress_callback: Callable[[int, int, str], None] | None = None
) -> list[Document]:
    """Load documents from configured directory.

    Args:
        progress_callback: Optional callback function(current, total, filepath) called for each file

    Returns:
        List of loaded Document objects with hashes
    """
    cfg = load_config()
    reader = SimpleDirectoryReader(
        input_dir=cfg.docs_dir_path,
        filename_as_id=True,
        recursive=True,
        required_exts=[cfg.docs_extension],
        exclude_hidden=False,
    )

    # Get file list to show progress
    file_paths = reader.list_resources()
    total_files = len(file_paths)

    if progress_callback and total_files > 0:
        progress_callback(0, total_files, "Starting...")

    # Load documents with progress tracking
    docs = []
    for idx, file_path in enumerate(file_paths, 1):
        # Load individual document
        doc_reader = SimpleDirectoryReader(
            input_files=[file_path],
            filename_as_id=True,
        )
        file_docs = doc_reader.load_data()

        # Add hashes
        for doc in file_docs:
            sha_hash = FileHasher.hash(Path(doc.metadata["file_path"]))
            doc.metadata[cfg.hash_field_name] = sha_hash
            logger.debug(f"Loaded document {doc.doc_id} with hash {sha_hash}")
            docs.append(doc)

        # Report progress
        if progress_callback:
            progress_callback(idx, total_files, file_path)

    return docs
