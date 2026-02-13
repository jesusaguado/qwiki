"""Unit tests for Indexer."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from src.indexer import Indexer
from src.domain.document_metadata import DocumentMetadata


@pytest.fixture
def temp_docs_dir():
    """Create a temporary directory with test markdown files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        docs_dir = Path(tmpdir)

        # Create some test markdown files
        (docs_dir / "doc1.md").write_text("# Document 1\nContent here.")
        (docs_dir / "doc2.md").write_text("# Document 2\nMore content.")

        # Create a subdirectory with a file
        subdir = docs_dir / "subdir"
        subdir.mkdir()
        (subdir / "doc3.md").write_text("# Document 3\nNested content.")

        yield docs_dir


@pytest.fixture
def mock_doc_manager():
    """Mock DocumentManager."""
    return Mock()


@pytest.fixture
def indexer(mock_doc_manager, temp_docs_dir):
    """Create Indexer with mocked dependencies."""
    return Indexer(
        document_manager=mock_doc_manager,
        docs_directory=temp_docs_dir,
    )


class TestIndexer:
    """Tests for Indexer class."""

    def test_init_invalid_directory(self, mock_doc_manager):
        """Test initialization with invalid directory."""
        with pytest.raises(FileNotFoundError):
            Indexer(mock_doc_manager, Path("/nonexistent/path"))

    def test_init_not_a_directory(self, mock_doc_manager):
        """Test initialization with file instead of directory."""
        with tempfile.NamedTemporaryFile() as tmp:
            with pytest.raises(NotADirectoryError):
                Indexer(mock_doc_manager, Path(tmp.name))

    def test_scan_directory(self, indexer, temp_docs_dir):
        """Test scanning directory for markdown files."""
        files = indexer.scan_directory()

        assert len(files) == 3
        assert all(f.suffix == ".md" for f in files)
        assert all(f.is_absolute() for f in files)

        # Check that files are sorted
        file_names = [f.name for f in files]
        assert file_names == sorted(file_names)

    def test_detect_changes_all_new(self, indexer, temp_docs_dir):
        """Test detecting changes when all files are new."""
        current_files = set(indexer.scan_directory())
        indexed_docs = {}  # Empty index

        changes = indexer.detect_changes(current_files, indexed_docs)

        assert len(changes.new_files) == 3
        assert len(changes.modified_files) == 0
        assert len(changes.deleted_files) == 0
        assert changes.has_changes is True
        assert changes.total_changes == 3

    def test_detect_changes_all_deleted(self, indexer, temp_docs_dir):
        """Test detecting changes when all files are deleted."""
        current_files = set()  # Empty directory

        # Mock some indexed documents
        indexed_docs = {
            temp_docs_dir / "old1.md": Mock(content_hash="hash1"),
            temp_docs_dir / "old2.md": Mock(content_hash="hash2"),
        }

        changes = indexer.detect_changes(current_files, indexed_docs)

        assert len(changes.new_files) == 0
        assert len(changes.modified_files) == 0
        assert len(changes.deleted_files) == 2
        assert changes.has_changes is True

    @patch("src.indexer.compute_file_hash")
    def test_detect_changes_some_modified(
        self, mock_hash, indexer, temp_docs_dir
    ):
        """Test detecting modified files by hash comparison."""
        files = indexer.scan_directory()
        current_files = set(files)

        # Set up hash mocks: first file modified, second unchanged
        def hash_side_effect(path):
            if path == files[0]:
                return "new_hash_1"
            elif path == files[1]:
                return "old_hash_2"
            else:
                return "hash_3"

        mock_hash.side_effect = hash_side_effect

        # Mock indexed documents
        indexed_docs = {
            files[0]: Mock(content_hash="old_hash_1"),  # Modified
            files[1]: Mock(content_hash="old_hash_2"),  # Unchanged
        }

        changes = indexer.detect_changes(current_files, indexed_docs)

        assert len(changes.new_files) == 1  # files[2] is new
        assert len(changes.modified_files) == 1  # files[0] is modified
        assert files[0] in changes.modified_files
        assert len(changes.deleted_files) == 0

    def test_detect_changes_no_changes(self, indexer, temp_docs_dir):
        """Test detecting changes when nothing has changed."""
        files = indexer.scan_directory()
        current_files = set(files)

        # Mock indexed documents with matching hashes
        with patch("src.indexer.compute_file_hash") as mock_hash:
            mock_hash.return_value = "same_hash"

            indexed_docs = {
                f: Mock(content_hash="same_hash")
                for f in files
            }

            changes = indexer.detect_changes(current_files, indexed_docs)

        assert len(changes.new_files) == 0
        assert len(changes.modified_files) == 0
        assert len(changes.deleted_files) == 0
        assert changes.has_changes is False
        assert changes.total_changes == 0

    def test_refresh_no_changes(self, indexer, mock_doc_manager, temp_docs_dir):
        """Test refresh when there are no changes."""
        files = indexer.scan_directory()

        # Mock list_all_documents to return matching documents
        mock_docs = []
        for f in files:
            mock_doc = Mock()
            mock_doc.file_path = f
            mock_doc.content_hash = "hash123"
            mock_docs.append(mock_doc)

        mock_doc_manager.list_all_documents.return_value = mock_docs

        with patch("src.indexer.compute_file_hash", return_value="hash123"):
            result = indexer.refresh()

        assert result.added == 0
        assert result.updated == 0
        assert result.deleted == 0
        assert len(result.errors) == 0
        assert result.duration_seconds >= 0

    def test_refresh_with_new_files(self, indexer, mock_doc_manager):
        """Test refresh with new files to add."""
        mock_doc_manager.list_all_documents.return_value = []

        # Mock successful add operations
        mock_add_result = Mock()
        mock_add_result.success = True
        mock_doc_manager.add_document.return_value = mock_add_result

        result = indexer.refresh()

        assert result.added == 3  # All files are new
        assert result.updated == 0
        assert result.deleted == 0
        assert len(result.errors) == 0

    def test_refresh_with_deleted_files(
        self, indexer, mock_doc_manager, temp_docs_dir
    ):
        """Test refresh with files that need to be deleted."""
        # Mock indexed documents that don't exist in directory
        mock_docs = [
            Mock(file_path=temp_docs_dir / "deleted1.md"),
            Mock(file_path=temp_docs_dir / "deleted2.md"),
        ]
        mock_doc_manager.list_all_documents.return_value = mock_docs
        mock_doc_manager.delete_document.return_value = True

        result = indexer.refresh()

        assert result.added == 3  # Existing files are new
        assert result.updated == 0
        assert result.deleted == 2
        assert mock_doc_manager.delete_document.call_count == 2

    def test_refresh_with_errors(self, indexer, mock_doc_manager):
        """Test refresh handling errors gracefully."""
        mock_doc_manager.list_all_documents.return_value = []

        # Mock add operations with some failures
        def add_side_effect(file_path):
            result = Mock()
            if "doc1" in str(file_path):
                result.success = False
                result.error = "Test error"
            else:
                result.success = True
            return result

        mock_doc_manager.add_document.side_effect = add_side_effect

        result = indexer.refresh()

        assert result.added == 2  # 2 succeeded, 1 failed
        assert len(result.errors) == 1
        assert "Test error" in result.errors[0]

    def test_rebuild_clears_and_reindexes(
        self, indexer, mock_doc_manager, temp_docs_dir
    ):
        """Test rebuild clears existing index and reindexes all files."""
        from unittest.mock import patch
        from src.db.reset import ResetResult

        # Mock reset_database function (it's imported inside rebuild method)
        with patch("src.db.reset.reset_database") as mock_reset:
            mock_reset.return_value = ResetResult(
                success=True,
                documents_deleted=1,
                embeddings_deleted=5,
                orphans_deleted=0,
                duration_seconds=0.1,
            )

            # Mock successful add operations
            mock_add_result = Mock()
            mock_add_result.success = True
            mock_doc_manager.add_document.return_value = mock_add_result

            result = indexer.rebuild()

            # Should call reset_database
            assert mock_reset.call_count == 1

            # Should index all files
            assert result.indexed == 3
            assert len(result.errors) == 0
            assert result.duration_seconds >= 0

    def test_rebuild_with_errors(self, indexer, mock_doc_manager):
        """Test rebuild handling errors during indexing."""
        mock_doc_manager.list_all_documents.return_value = []

        # Mock add operations with failures
        def add_side_effect(file_path):
            result = Mock()
            if "doc2" in str(file_path):
                result.success = False
                result.error = "Indexing failed"
            else:
                result.success = True
            return result

        mock_doc_manager.add_document.side_effect = add_side_effect

        result = indexer.rebuild()

        assert result.indexed == 2  # 2 succeeded, 1 failed
        assert len(result.errors) == 1
        assert "Indexing failed" in result.errors[0]
        assert result.has_errors is True


class TestChangeSet:
    """Tests for ChangeSet dataclass."""

    def test_total_changes(self):
        """Test total_changes property."""
        from src.domain.document_metadata import ChangeSet

        changes = ChangeSet(
            new_files=[Path("a"), Path("b")],
            modified_files=[Path("c")],
            deleted_files=[Path("d"), Path("e"), Path("f")],
        )

        assert changes.total_changes == 6

    def test_has_changes_true(self):
        """Test has_changes returns True when changes exist."""
        from src.domain.document_metadata import ChangeSet

        changes = ChangeSet(
            new_files=[Path("a")],
            modified_files=[],
            deleted_files=[],
        )

        assert changes.has_changes is True

    def test_has_changes_false(self):
        """Test has_changes returns False when no changes."""
        from src.domain.document_metadata import ChangeSet

        changes = ChangeSet(
            new_files=[],
            modified_files=[],
            deleted_files=[],
        )

        assert changes.has_changes is False
