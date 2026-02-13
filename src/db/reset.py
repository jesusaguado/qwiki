"""Database reset utilities for clearing indexed documents and embeddings."""

import logging
import time
from dataclasses import dataclass
from typing import Optional

from src.db.connection import get_db_cursor

logger = logging.getLogger(__name__)


@dataclass
class DatabaseCounts:
    """Current counts of database entities."""

    document_count: int
    embedding_count: int
    orphan_count: int


@dataclass
class ResetResult:
    """Result of a database reset operation."""

    success: bool
    documents_deleted: int
    embeddings_deleted: int
    orphans_deleted: int
    duration_seconds: float
    error: Optional[str] = None


def get_database_counts() -> DatabaseCounts:
    """
    Get current counts of documents, embeddings, and orphaned chunks.

    Returns:
        DatabaseCounts with current counts

    Raises:
        Exception: If database query fails
    """
    try:
        with get_db_cursor() as cursor:
            # Count documents
            cursor.execute("SELECT COUNT(*) FROM documents")
            document_count = cursor.fetchone()[0]

            # Count embeddings
            cursor.execute("SELECT COUNT(*) FROM data_embeddings")
            embedding_count = cursor.fetchone()[0]

            # Count orphaned embeddings (document_id is NULL)
            cursor.execute(
                "SELECT COUNT(*) FROM data_embeddings WHERE document_id IS NULL"
            )
            orphan_count = cursor.fetchone()[0]

            logger.debug(
                f"Current counts: {document_count} documents, "
                f"{embedding_count} embeddings, {orphan_count} orphans"
            )

            return DatabaseCounts(
                document_count=document_count,
                embedding_count=embedding_count,
                orphan_count=orphan_count,
            )

    except Exception as e:
        logger.error(f"Failed to get database counts: {e}")
        raise


def delete_orphaned_embeddings() -> int:
    """
    Delete orphaned embeddings (chunks without a parent document).

    Returns:
        Number of orphaned embeddings deleted

    Raises:
        Exception: If database operation fails
    """
    try:
        with get_db_cursor() as cursor:
            cursor.execute("DELETE FROM data_embeddings WHERE document_id IS NULL")
            deleted_count = cursor.rowcount
            logger.info(f"Deleted {deleted_count} orphaned embeddings")
            return deleted_count

    except Exception as e:
        logger.error(f"Failed to delete orphaned embeddings: {e}")
        raise


def reset_database(delete_orphans: bool = True) -> ResetResult:
    """
    Reset database to clean slate by deleting all indexed documents and embeddings.

    This operation:
    1. Deletes all rows from documents table
    2. CASCADE automatically deletes all related embeddings
    3. Optionally deletes any remaining orphaned embeddings
    4. Leaves table structures and indexes intact

    Args:
        delete_orphans: If True, also delete orphaned embeddings after reset

    Returns:
        ResetResult with counts and status
    """
    start_time = time.time()

    try:
        # Get counts before deletion
        counts_before = get_database_counts()
        logger.info(
            f"Starting reset - {counts_before.document_count} documents, "
            f"{counts_before.embedding_count} embeddings to delete"
        )

        with get_db_cursor() as cursor:
            # Delete all documents (CASCADE will delete related embeddings)
            cursor.execute("DELETE FROM documents")
            documents_deleted = cursor.rowcount

            logger.info(f"Deleted {documents_deleted} documents from documents table")

            # Verify CASCADE worked - count remaining embeddings
            cursor.execute("SELECT COUNT(*) FROM data_embeddings")
            remaining_embeddings = cursor.fetchone()[0]

            embeddings_deleted = counts_before.embedding_count - remaining_embeddings
            logger.info(
                f"CASCADE deleted {embeddings_deleted} embeddings, "
                f"{remaining_embeddings} remaining"
            )

            # Delete orphans if requested and any exist
            orphans_deleted = 0
            if delete_orphans and remaining_embeddings > 0:
                cursor.execute(
                    "DELETE FROM data_embeddings WHERE document_id IS NULL"
                )
                orphans_deleted = cursor.rowcount
                logger.info(f"Deleted {orphans_deleted} orphaned embeddings")
                remaining_embeddings -= orphans_deleted

            # Verify final state
            if remaining_embeddings > 0:
                logger.warning(
                    f"Warning: {remaining_embeddings} embeddings remain after reset"
                )

        duration = time.time() - start_time

        logger.info(
            f"Reset complete in {duration:.2f}s - "
            f"{documents_deleted} docs, {embeddings_deleted + orphans_deleted} embeddings deleted"
        )

        return ResetResult(
            success=True,
            documents_deleted=documents_deleted,
            embeddings_deleted=embeddings_deleted,
            orphans_deleted=orphans_deleted,
            duration_seconds=duration,
        )

    except Exception as e:
        duration = time.time() - start_time
        error_msg = f"Failed to reset database: {e}"
        logger.error(error_msg)

        return ResetResult(
            success=False,
            documents_deleted=0,
            embeddings_deleted=0,
            orphans_deleted=0,
            duration_seconds=duration,
            error=error_msg,
        )
