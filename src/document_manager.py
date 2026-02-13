"""Document lifecycle management for the RAG index."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import UUID

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.schema import Document
from llama_index.embeddings.ollama.base import BaseEmbedding
from llama_index.core.vector_stores.types import BasePydanticVectorStore

from src.db.connection import get_db_cursor
from src.domain.document_metadata import (
    DocumentAddResult,
    DocumentMetadata,
    DocumentUpdateResult,
)
from src.utils.document_hash import compute_file_hash

logger = logging.getLogger(__name__)


class DocumentManager:
    """Manages document lifecycle in the RAG index."""

    def __init__(
        self,
        vector_store: BasePydanticVectorStore,
        embed_model: BaseEmbedding,
    ):
        """
        Initialize DocumentManager.

        Args:
            vector_store: LlamaIndex vector store for embeddings
            embed_model: Embedding model for generating vectors
        """
        self.vector_store = vector_store
        self.embed_model = embed_model

    def add_document(self, file_path: Path) -> DocumentAddResult:
        """
        Add a single document to the index.

        If document already exists with same hash, skips indexing.
        If document exists with different hash, performs update instead.

        Args:
            file_path: Path to the markdown file

        Returns:
            DocumentAddResult with success status and metadata
        """
        file_path = Path(file_path).absolute()

        # Validate file exists
        if not file_path.exists():
            return DocumentAddResult(
                success=False,
                file_path=file_path,
                error=f"File not found: {file_path}",
            )

        if not file_path.is_file():
            return DocumentAddResult(
                success=False,
                file_path=file_path,
                error=f"Path is not a file: {file_path}",
            )

        try:
            # Compute content hash
            content_hash = compute_file_hash(file_path)

            # Check if document already exists
            existing = self.get_document_metadata(file_path)
            if existing:
                if existing.content_hash == content_hash:
                    logger.info(f"Document unchanged, skipping: {file_path}")
                    return DocumentAddResult(
                        success=True,
                        file_path=file_path,
                        doc_id=existing.id,
                        chunks_created=0,
                        error="Document already indexed with same hash (skipped)",
                    )
                else:
                    # Hash differs, update instead
                    logger.info(f"Document exists but changed, updating: {file_path}")
                    update_result = self.update_document(file_path)
                    return DocumentAddResult(
                        success=update_result.success,
                        file_path=file_path,
                        doc_id=update_result.doc_id,
                        chunks_created=update_result.chunks_created,
                        error=update_result.error,
                    )

            # Load document with LlamaIndex
            logger.info(f"Loading document: {file_path}")
            reader = SimpleDirectoryReader(input_files=[str(file_path)])
            docs = reader.load_data()

            if not docs:
                return DocumentAddResult(
                    success=False,
                    file_path=file_path,
                    error="No documents loaded by LlamaIndex",
                )

            # Get the LlamaIndex document (should be only one)
            doc = docs[0]
            doc_id = UUID(doc.doc_id)

            # Get file metadata
            stat = file_path.stat()
            file_size = stat.st_size
            last_modified = datetime.fromtimestamp(stat.st_mtime)
            indexed_at = datetime.now()

            # Embed and store chunks in vector store
            logger.info(f"Embedding document: {file_path}")
            storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
            index = VectorStoreIndex.from_documents(
                documents=[doc],
                storage_context=storage_context,
                embed_model=self.embed_model,
                show_progress=False,
            )

            # Count chunks by querying the vector store
            chunk_count = self._count_chunks_for_document(doc_id)

            # Insert document metadata into database
            logger.info(f"Storing document metadata: {file_path}")
            with get_db_cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO documents (
                        id, file_path, file_name, content_hash, file_size,
                        last_modified, indexed_at, chunk_count, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        str(doc_id),
                        str(file_path),
                        file_path.name,
                        content_hash,
                        file_size,
                        last_modified,
                        indexed_at,
                        chunk_count,
                        "active",
                    ),
                )

                # Update document_id in embeddings table
                cursor.execute(
                    """
                    UPDATE data_embeddings
                    SET document_id = %s
                    WHERE metadata_->>'ref_doc_id' = %s;
                    """,
                    (str(doc_id), str(doc_id)),
                )

            logger.info(
                f"✓ Added document {file_path.name} "
                f"(id={doc_id}, chunks={chunk_count})"
            )

            return DocumentAddResult(
                success=True,
                file_path=file_path,
                doc_id=doc_id,
                chunks_created=chunk_count,
            )

        except Exception as e:
            logger.error(f"Failed to add document {file_path}: {e}")
            return DocumentAddResult(
                success=False,
                file_path=file_path,
                error=str(e),
            )

    def update_document(self, file_path: Path) -> DocumentUpdateResult:
        """
        Update an existing document (re-index if content changed).

        Args:
            file_path: Path to the markdown file

        Returns:
            DocumentUpdateResult with success status and metadata
        """
        file_path = Path(file_path).absolute()

        # Get existing document metadata
        existing = self.get_document_metadata(file_path)
        if not existing:
            return DocumentUpdateResult(
                success=False,
                file_path=file_path,
                changed=False,
                error="Document not found in index",
            )

        try:
            # Compute current content hash
            current_hash = compute_file_hash(file_path)

            # Compare hashes
            if current_hash == existing.content_hash:
                logger.info(f"Document unchanged, skipping update: {file_path}")
                return DocumentUpdateResult(
                    success=True,
                    file_path=file_path,
                    changed=False,
                    doc_id=existing.id,
                    chunks_created=0,
                )

            logger.info(f"Document changed, re-indexing: {file_path}")

            # Delete old chunks from vector store
            self._delete_chunks_for_document(existing.id)

            # Load and re-embed document
            reader = SimpleDirectoryReader(input_files=[str(file_path)])
            docs = reader.load_data()

            if not docs:
                return DocumentUpdateResult(
                    success=False,
                    file_path=file_path,
                    changed=False,
                    error="No documents loaded by LlamaIndex",
                )

            doc = docs[0]
            new_doc_id = UUID(doc.doc_id)

            # If doc_id changed (shouldn't happen, but handle it)
            if new_doc_id != existing.id:
                logger.warning(
                    f"Document ID changed during update: {existing.id} -> {new_doc_id}"
                )
                # Delete old document record
                self.delete_document(file_path)
                # Add as new document
                add_result = self.add_document(file_path)
                return DocumentUpdateResult(
                    success=add_result.success,
                    file_path=file_path,
                    changed=True,
                    doc_id=add_result.doc_id,
                    chunks_created=add_result.chunks_created,
                    error=add_result.error,
                )

            # Re-embed document
            storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
            index = VectorStoreIndex.from_documents(
                documents=[doc],
                storage_context=storage_context,
                embed_model=self.embed_model,
                show_progress=False,
            )

            # Get updated file metadata
            stat = file_path.stat()
            file_size = stat.st_size
            last_modified = datetime.fromtimestamp(stat.st_mtime)
            indexed_at = datetime.now()

            # Count new chunks
            chunk_count = self._count_chunks_for_document(new_doc_id)

            # Update database
            with get_db_cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE documents
                    SET content_hash = %s,
                        file_size = %s,
                        last_modified = %s,
                        indexed_at = %s,
                        chunk_count = %s
                    WHERE id = %s;
                    """,
                    (
                        current_hash,
                        file_size,
                        last_modified,
                        indexed_at,
                        chunk_count,
                        str(existing.id),
                    ),
                )

                # Update document_id in new embeddings
                cursor.execute(
                    """
                    UPDATE data_embeddings
                    SET document_id = %s
                    WHERE metadata_->>'ref_doc_id' = %s;
                    """,
                    (str(new_doc_id), str(new_doc_id)),
                )

            logger.info(
                f"✓ Updated document {file_path.name} "
                f"(chunks={chunk_count})"
            )

            return DocumentUpdateResult(
                success=True,
                file_path=file_path,
                changed=True,
                doc_id=existing.id,
                chunks_created=chunk_count,
            )

        except Exception as e:
            logger.error(f"Failed to update document {file_path}: {e}")
            return DocumentUpdateResult(
                success=False,
                file_path=file_path,
                changed=False,
                error=str(e),
            )

    def delete_document(self, file_path: Path) -> bool:
        """
        Delete a document from the index.

        Deletes document record from database, which CASCADE deletes
        all chunks from data_embeddings table.

        Args:
            file_path: Path to the document

        Returns:
            True if deleted successfully, False otherwise
        """
        file_path = Path(file_path).absolute()

        # Get document metadata to get the ID
        doc_meta = self.get_document_metadata(file_path)
        if not doc_meta:
            logger.warning(f"Document not found for deletion: {file_path}")
            return False

        try:
            # Delete from documents table (CASCADE deletes chunks)
            with get_db_cursor() as cursor:
                cursor.execute(
                    "DELETE FROM documents WHERE id = %s;",
                    (str(doc_meta.id),),
                )
                deleted_count = cursor.rowcount

            if deleted_count > 0:
                logger.info(f"✓ Deleted document {file_path.name} (id={doc_meta.id})")
                return True
            else:
                logger.warning(f"No document deleted for {file_path}")
                return False

        except Exception as e:
            logger.error(f"Failed to delete document {file_path}: {e}")
            return False

    def get_document_metadata(self, file_path: Path) -> Optional[DocumentMetadata]:
        """
        Get metadata for a document by file path.

        Args:
            file_path: Path to the document

        Returns:
            DocumentMetadata if found, None otherwise
        """
        file_path = Path(file_path).absolute()

        try:
            with get_db_cursor(dict_cursor=True) as cursor:
                cursor.execute(
                    """
                    SELECT id, file_path, file_name, content_hash, file_size,
                           last_modified, indexed_at, last_queried_at,
                           chunk_count, status, created_at
                    FROM documents
                    WHERE file_path = %s;
                    """,
                    (str(file_path),),
                )
                row = cursor.fetchone()

                if not row:
                    return None

                return DocumentMetadata(
                    id=UUID(row["id"]),
                    file_path=Path(row["file_path"]),
                    file_name=row["file_name"],
                    content_hash=row["content_hash"],
                    file_size=row["file_size"],
                    last_modified=row["last_modified"],
                    indexed_at=row["indexed_at"],
                    last_queried_at=row["last_queried_at"],
                    chunk_count=row["chunk_count"],
                    status=row["status"],
                    created_at=row["created_at"],
                )

        except Exception as e:
            logger.error(f"Failed to get document metadata for {file_path}: {e}")
            return None

    def list_all_documents(self) -> list[DocumentMetadata]:
        """
        List all indexed documents.

        Returns:
            List of DocumentMetadata for all documents
        """
        try:
            with get_db_cursor(dict_cursor=True) as cursor:
                cursor.execute(
                    """
                    SELECT id, file_path, file_name, content_hash, file_size,
                           last_modified, indexed_at, last_queried_at,
                           chunk_count, status, created_at
                    FROM documents
                    WHERE status = 'active'
                    ORDER BY indexed_at DESC;
                    """
                )
                rows = cursor.fetchall()

                return [
                    DocumentMetadata(
                        id=UUID(row["id"]),
                        file_path=Path(row["file_path"]),
                        file_name=row["file_name"],
                        content_hash=row["content_hash"],
                        file_size=row["file_size"],
                        last_modified=row["last_modified"],
                        indexed_at=row["indexed_at"],
                        last_queried_at=row["last_queried_at"],
                        chunk_count=row["chunk_count"],
                        status=row["status"],
                        created_at=row["created_at"],
                    )
                    for row in rows
                ]

        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []

    def document_exists(self, file_path: Path) -> bool:
        """
        Check if a document is indexed.

        Args:
            file_path: Path to the document

        Returns:
            True if document exists in index, False otherwise
        """
        return self.get_document_metadata(file_path) is not None

    def _count_chunks_for_document(self, doc_id: UUID) -> int:
        """Count chunks for a document in the vector store."""
        try:
            with get_db_cursor() as cursor:
                cursor.execute(
                    """
                    SELECT COUNT(*)
                    FROM data_embeddings
                    WHERE metadata_->>'ref_doc_id' = %s;
                    """,
                    (str(doc_id),),
                )
                count = cursor.fetchone()[0]
                return count
        except Exception as e:
            logger.error(f"Failed to count chunks for document {doc_id}: {e}")
            return 0

    def _delete_chunks_for_document(self, doc_id: UUID) -> int:
        """Delete all chunks for a document from the vector store."""
        try:
            with get_db_cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM data_embeddings
                    WHERE document_id = %s;
                    """,
                    (str(doc_id),),
                )
                deleted = cursor.rowcount
                logger.debug(f"Deleted {deleted} chunks for document {doc_id}")
                return deleted
        except Exception as e:
            logger.error(f"Failed to delete chunks for document {doc_id}: {e}")
            return 0
