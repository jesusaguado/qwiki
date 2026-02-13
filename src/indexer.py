"""Bulk indexing operations for the RAG index."""

import logging
import time
from pathlib import Path

from src.document_manager import DocumentManager
from src.domain.document_metadata import ChangeSet, RefreshResult, RebuildResult
from src.utils.document_hash import compute_file_hash

logger = logging.getLogger(__name__)


class Indexer:
    """Handles bulk indexing operations (refresh, rebuild)."""

    def __init__(self, document_manager: DocumentManager, docs_directory: Path):
        """
        Initialize Indexer.

        Args:
            document_manager: DocumentManager instance for CRUD operations
            docs_directory: Root directory containing markdown files
        """
        self.doc_manager = document_manager
        self.docs_dir = Path(docs_directory).absolute()

        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Documentation directory not found: {self.docs_dir}")

        if not self.docs_dir.is_dir():
            raise NotADirectoryError(
                f"Path is not a directory: {self.docs_dir}"
            )

    def refresh(self) -> RefreshResult:
        """
        Perform incremental refresh of the index.

        Scans documentation directory, detects changes (new, modified, deleted files),
        and updates only what has changed.

        Returns:
            RefreshResult with statistics and errors
        """
        start_time = time.time()
        logger.info("=" * 60)
        logger.info("Starting incremental refresh...")
        logger.info(f"Documentation directory: {self.docs_dir}")
        logger.info("=" * 60)

        # Scan directory for current files
        current_files = self.scan_directory()
        logger.info(f"Found {len(current_files)} markdown files in directory")

        # Get all indexed documents
        indexed_docs = self.doc_manager.list_all_documents()
        indexed_paths = {doc.file_path: doc for doc in indexed_docs}
        logger.info(f"Found {len(indexed_docs)} documents in index")

        # Detect changes
        changes = self.detect_changes(set(current_files), indexed_paths)
        logger.info(
            f"Changes detected: {len(changes.new_files)} new, "
            f"{len(changes.modified_files)} modified, "
            f"{len(changes.deleted_files)} deleted"
        )

        if not changes.has_changes:
            duration = time.time() - start_time
            logger.info("✓ No changes detected, index is up to date")
            logger.info("=" * 60)
            return RefreshResult(
                added=0,
                updated=0,
                deleted=0,
                errors=[],
                duration_seconds=duration,
            )

        # Process changes
        added_count = 0
        updated_count = 0
        deleted_count = 0
        errors = []

        # Delete removed files
        for file_path in changes.deleted_files:
            logger.info(f"Deleting: {file_path.name}")
            if self.doc_manager.delete_document(file_path):
                deleted_count += 1
            else:
                errors.append(f"Failed to delete: {file_path}")

        # Add new files
        for file_path in changes.new_files:
            logger.info(f"Adding: {file_path.name}")
            result = self.doc_manager.add_document(file_path)
            if result.success:
                added_count += 1
            else:
                errors.append(f"Failed to add {file_path}: {result.error}")

        # Update modified files
        for file_path in changes.modified_files:
            logger.info(f"Updating: {file_path.name}")
            result = self.doc_manager.update_document(file_path)
            if result.success and result.changed:
                updated_count += 1
            elif not result.success:
                errors.append(f"Failed to update {file_path}: {result.error}")

        duration = time.time() - start_time

        logger.info("=" * 60)
        logger.info("Refresh complete!")
        logger.info(f"  Added: {added_count}")
        logger.info(f"  Updated: {updated_count}")
        logger.info(f"  Deleted: {deleted_count}")
        logger.info(f"  Errors: {len(errors)}")
        logger.info(f"  Duration: {duration:.2f}s")
        logger.info("=" * 60)

        if errors:
            logger.warning("Errors encountered:")
            for error in errors:
                logger.warning(f"  - {error}")

        return RefreshResult(
            added=added_count,
            updated=updated_count,
            deleted=deleted_count,
            errors=errors,
            duration_seconds=duration,
        )

    def rebuild(self) -> RebuildResult:
        """
        Perform full rebuild of the index.

        Clears all indexed documents and re-indexes all markdown files
        in the documentation directory.

        Returns:
            RebuildResult with statistics and errors
        """
        from src.db.reset import reset_database

        start_time = time.time()
        logger.info("=" * 60)
        logger.info("Starting full rebuild...")
        logger.info(f"Documentation directory: {self.docs_dir}")
        logger.info("=" * 60)

        # Clear existing index using reset utility
        logger.info("Clearing existing index...")
        reset_result = reset_database()
        if not reset_result.success:
            raise RuntimeError(f"Failed to clear database: {reset_result.error}")

        logger.info(
            f"✓ Cleared {reset_result.documents_deleted} documents, "
            f"{reset_result.embeddings_deleted} embeddings from index"
        )

        # Scan directory for all files
        all_files = self.scan_directory()
        logger.info(f"Found {len(all_files)} markdown files to index")

        # Index all files
        indexed_count = 0
        errors = []

        for file_path in all_files:
            logger.info(f"Indexing: {file_path.name}")
            result = self.doc_manager.add_document(file_path)
            if result.success:
                indexed_count += 1
            else:
                errors.append(f"Failed to index {file_path}: {result.error}")

        duration = time.time() - start_time

        logger.info("=" * 60)
        logger.info("Rebuild complete!")
        logger.info(f"  Indexed: {indexed_count}")
        logger.info(f"  Errors: {len(errors)}")
        logger.info(f"  Duration: {duration:.2f}s")
        logger.info("=" * 60)

        if errors:
            logger.warning("Errors encountered:")
            for error in errors:
                logger.warning(f"  - {error}")

        return RebuildResult(
            indexed=indexed_count,
            errors=errors,
            duration_seconds=duration,
        )

    def scan_directory(self) -> list[Path]:
        """
        Scan documentation directory for all markdown files.

        Returns:
            List of absolute paths to markdown files
        """
        markdown_files = sorted(self.docs_dir.rglob("*.md"))
        return [f.absolute() for f in markdown_files if f.is_file()]

    def detect_changes(
        self,
        current_files: set[Path],
        indexed_docs: dict[Path, any],
    ) -> ChangeSet:
        """
        Detect which files are new, modified, or deleted.

        Args:
            current_files: Set of file paths currently in directory
            indexed_docs: Dict mapping file paths to DocumentMetadata

        Returns:
            ChangeSet with lists of new, modified, and deleted files
        """
        indexed_paths = set(indexed_docs.keys())

        # Files in directory but not in index = new
        new_files = sorted(current_files - indexed_paths)

        # Files in index but not in directory = deleted
        deleted_files = sorted(indexed_paths - current_files)

        # Files in both = potentially modified (check hash)
        common_files = current_files & indexed_paths
        modified_files = []

        for file_path in sorted(common_files):
            doc_meta = indexed_docs[file_path]
            try:
                current_hash = compute_file_hash(file_path)
                if current_hash != doc_meta.content_hash:
                    modified_files.append(file_path)
            except Exception as e:
                logger.warning(f"Failed to hash {file_path}: {e}")
                # Treat as modified to trigger re-index
                modified_files.append(file_path)

        return ChangeSet(
            new_files=new_files,
            modified_files=modified_files,
            deleted_files=deleted_files,
        )
