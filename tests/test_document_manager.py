"""Unit tests for DocumentManager."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from uuid import UUID, uuid4

import pytest

from src.document_manager import DocumentManager
from src.domain.document_metadata import DocumentMetadata


@pytest.fixture
def temp_file():
    """Create a temporary markdown file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write("# Test Document\n\nThis is test content.")
        temp_path = Path(f.name)

    yield temp_path

    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


@pytest.fixture
def mock_vector_store():
    """Mock vector store."""
    return MagicMock()


@pytest.fixture
def mock_embed_model():
    """Mock embedding model."""
    return MagicMock()


@pytest.fixture
def doc_manager(mock_vector_store, mock_embed_model):
    """Create DocumentManager with mocked dependencies."""
    return DocumentManager(
        vector_store=mock_vector_store,
        embed_model=mock_embed_model,
    )


class TestDocumentManager:
    """Tests for DocumentManager class."""

    def test_add_document_file_not_found(self, doc_manager):
        """Test adding a non-existent file."""
        result = doc_manager.add_document(Path("/nonexistent/file.md"))

        assert not result.success
        assert "File not found" in result.error
        assert result.chunks_created == 0

    def test_add_document_not_a_file(self, doc_manager):
        """Test adding a directory instead of a file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = doc_manager.add_document(Path(tmpdir))

            assert not result.success
            assert "not a file" in result.error

    @patch("src.document_manager.compute_file_hash")
    @patch("src.document_manager.SimpleDirectoryReader")
    @patch("src.document_manager.VectorStoreIndex")
    @patch("src.document_manager.get_db_cursor")
    def test_add_document_success(
        self,
        mock_get_cursor,
        mock_index_class,
        mock_reader_class,
        mock_hash,
        doc_manager,
        temp_file,
    ):
        """Test successfully adding a new document."""
        # Setup mocks
        mock_hash.return_value = "abc123hash"

        mock_doc = Mock()
        test_uuid = uuid4()
        mock_doc.doc_id = str(test_uuid)

        mock_reader = Mock()
        mock_reader.load_data.return_value = [mock_doc]
        mock_reader_class.return_value = mock_reader

        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = [5]  # chunk count
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        # Mock get_document_metadata to return None (document doesn't exist)
        with patch.object(doc_manager, "get_document_metadata", return_value=None):
            result = doc_manager.add_document(temp_file)

        assert result.success
        assert result.file_path == temp_file.absolute()
        assert result.doc_id == test_uuid
        assert result.chunks_created == 5
        assert result.error is None

        # Verify database insert was called
        assert mock_cursor.execute.call_count >= 1

    @patch("src.document_manager.compute_file_hash")
    def test_add_document_already_exists_same_hash(
        self, mock_hash, doc_manager, temp_file
    ):
        """Test adding a document that already exists with the same hash."""
        mock_hash.return_value = "abc123hash"

        # Mock existing document with same hash
        existing_doc = DocumentMetadata(
            id=uuid4(),
            file_path=temp_file,
            file_name=temp_file.name,
            content_hash="abc123hash",
            file_size=1000,
            last_modified=datetime.now(),
            indexed_at=datetime.now(),
            last_queried_at=None,
            chunk_count=3,
            status="active",
            created_at=datetime.now(),
        )

        with patch.object(
            doc_manager, "get_document_metadata", return_value=existing_doc
        ):
            result = doc_manager.add_document(temp_file)

        assert result.success
        assert result.chunks_created == 0
        assert "already indexed" in result.error.lower()

    @patch("src.document_manager.compute_file_hash")
    def test_add_document_exists_different_hash_triggers_update(
        self, mock_hash, doc_manager, temp_file
    ):
        """Test adding a document that exists but with different hash triggers update."""
        mock_hash.return_value = "new_hash"

        # Mock existing document with different hash
        existing_doc = DocumentMetadata(
            id=uuid4(),
            file_path=temp_file,
            file_name=temp_file.name,
            content_hash="old_hash",
            file_size=1000,
            last_modified=datetime.now(),
            indexed_at=datetime.now(),
            last_queried_at=None,
            chunk_count=3,
            status="active",
            created_at=datetime.now(),
        )

        # Mock update_document to return success
        mock_update_result = Mock()
        mock_update_result.success = True
        mock_update_result.doc_id = existing_doc.id
        mock_update_result.chunks_created = 4
        mock_update_result.error = None

        with patch.object(doc_manager, "get_document_metadata", return_value=existing_doc):
            with patch.object(doc_manager, "update_document", return_value=mock_update_result):
                result = doc_manager.add_document(temp_file)

        assert result.success
        assert result.chunks_created == 4

    @patch("src.document_manager.get_db_cursor")
    def test_delete_document_success(self, mock_get_cursor, doc_manager, temp_file):
        """Test successfully deleting a document."""
        test_uuid = uuid4()

        # Mock document metadata
        mock_doc = DocumentMetadata(
            id=test_uuid,
            file_path=temp_file,
            file_name=temp_file.name,
            content_hash="abc123",
            file_size=1000,
            last_modified=datetime.now(),
            indexed_at=datetime.now(),
            last_queried_at=None,
            chunk_count=3,
            status="active",
            created_at=datetime.now(),
        )

        mock_cursor = MagicMock()
        mock_cursor.rowcount = 1
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        with patch.object(doc_manager, "get_document_metadata", return_value=mock_doc):
            result = doc_manager.delete_document(temp_file)

        assert result is True
        mock_cursor.execute.assert_called_once()

    def test_delete_document_not_found(self, doc_manager, temp_file):
        """Test deleting a document that doesn't exist."""
        with patch.object(doc_manager, "get_document_metadata", return_value=None):
            result = doc_manager.delete_document(temp_file)

        assert result is False

    @patch("src.document_manager.get_db_cursor")
    def test_get_document_metadata_found(self, mock_get_cursor, doc_manager, temp_file):
        """Test getting metadata for an existing document."""
        test_uuid = uuid4()

        mock_row = {
            "id": str(test_uuid),
            "file_path": str(temp_file),
            "file_name": temp_file.name,
            "content_hash": "abc123",
            "file_size": 1000,
            "last_modified": datetime.now(),
            "indexed_at": datetime.now(),
            "last_queried_at": None,
            "chunk_count": 3,
            "status": "active",
            "created_at": datetime.now(),
        }

        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = mock_row
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        result = doc_manager.get_document_metadata(temp_file)

        assert result is not None
        assert result.id == test_uuid
        assert result.file_path == temp_file.absolute()
        assert result.content_hash == "abc123"

    @patch("src.document_manager.get_db_cursor")
    def test_get_document_metadata_not_found(
        self, mock_get_cursor, doc_manager, temp_file
    ):
        """Test getting metadata for a non-existent document."""
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        result = doc_manager.get_document_metadata(temp_file)

        assert result is None

    @patch("src.document_manager.get_db_cursor")
    def test_list_all_documents(self, mock_get_cursor, doc_manager):
        """Test listing all documents."""
        test_uuid1 = uuid4()
        test_uuid2 = uuid4()

        mock_rows = [
            {
                "id": str(test_uuid1),
                "file_path": "/path/to/doc1.md",
                "file_name": "doc1.md",
                "content_hash": "hash1",
                "file_size": 1000,
                "last_modified": datetime.now(),
                "indexed_at": datetime.now(),
                "last_queried_at": None,
                "chunk_count": 3,
                "status": "active",
                "created_at": datetime.now(),
            },
            {
                "id": str(test_uuid2),
                "file_path": "/path/to/doc2.md",
                "file_name": "doc2.md",
                "content_hash": "hash2",
                "file_size": 2000,
                "last_modified": datetime.now(),
                "indexed_at": datetime.now(),
                "last_queried_at": None,
                "chunk_count": 5,
                "status": "active",
                "created_at": datetime.now(),
            },
        ]

        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = mock_rows
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        result = doc_manager.list_all_documents()

        assert len(result) == 2
        assert result[0].id == test_uuid1
        assert result[1].id == test_uuid2

    def test_document_exists_true(self, doc_manager, temp_file):
        """Test document_exists returns True when document exists."""
        mock_doc = Mock()
        with patch.object(doc_manager, "get_document_metadata", return_value=mock_doc):
            assert doc_manager.document_exists(temp_file) is True

    def test_document_exists_false(self, doc_manager, temp_file):
        """Test document_exists returns False when document doesn't exist."""
        with patch.object(doc_manager, "get_document_metadata", return_value=None):
            assert doc_manager.document_exists(temp_file) is False

    @patch("src.document_manager.get_db_cursor")
    def test_count_chunks_for_document(self, mock_get_cursor, doc_manager):
        """Test counting chunks for a document."""
        test_uuid = uuid4()

        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = [7]
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        count = doc_manager._count_chunks_for_document(test_uuid)

        assert count == 7

    @patch("src.document_manager.get_db_cursor")
    def test_delete_chunks_for_document(self, mock_get_cursor, doc_manager):
        """Test deleting chunks for a document."""
        test_uuid = uuid4()

        mock_cursor = MagicMock()
        mock_cursor.rowcount = 5
        mock_get_cursor.return_value.__enter__.return_value = mock_cursor

        deleted = doc_manager._delete_chunks_for_document(test_uuid)

        assert deleted == 5
        mock_cursor.execute.assert_called_once()
