"""Unit tests for database reset utilities."""

from unittest.mock import MagicMock, Mock, patch

import pytest

from src.db.reset import (
    DatabaseCounts,
    ResetResult,
    delete_orphaned_embeddings,
    get_database_counts,
    reset_database,
)


@pytest.fixture
def mock_cursor():
    """Create a mock database cursor."""
    cursor = MagicMock()
    cursor.rowcount = 0
    cursor.fetchone = Mock(return_value=[0])
    return cursor


@pytest.fixture
def mock_db_cursor(mock_cursor):
    """Mock get_db_cursor context manager."""
    with patch("src.db.reset.get_db_cursor") as mock:
        mock.return_value.__enter__ = Mock(return_value=mock_cursor)
        mock.return_value.__exit__ = Mock(return_value=False)
        yield mock


class TestGetDatabaseCounts:
    """Tests for get_database_counts()."""

    def test_get_counts_success(self, mock_db_cursor, mock_cursor):
        """Test successfully retrieving database counts."""
        # Mock query results
        mock_cursor.fetchone.side_effect = [
            [45],  # document count
            [234],  # embedding count
            [8],  # orphan count
        ]

        counts = get_database_counts()

        assert counts.document_count == 45
        assert counts.embedding_count == 234
        assert counts.orphan_count == 8

        # Verify correct queries were executed
        assert mock_cursor.execute.call_count == 3
        mock_cursor.execute.assert_any_call("SELECT COUNT(*) FROM documents")
        mock_cursor.execute.assert_any_call("SELECT COUNT(*) FROM data_embeddings")
        mock_cursor.execute.assert_any_call(
            "SELECT COUNT(*) FROM data_embeddings WHERE document_id IS NULL"
        )

    def test_get_counts_zero_documents(self, mock_db_cursor, mock_cursor):
        """Test getting counts when database is empty."""
        mock_cursor.fetchone.side_effect = [
            [0],  # document count
            [0],  # embedding count
            [0],  # orphan count
        ]

        counts = get_database_counts()

        assert counts.document_count == 0
        assert counts.embedding_count == 0
        assert counts.orphan_count == 0

    def test_get_counts_with_orphans_only(self, mock_db_cursor, mock_cursor):
        """Test getting counts when only orphaned embeddings exist."""
        mock_cursor.fetchone.side_effect = [
            [0],  # document count
            [8],  # embedding count (orphans)
            [8],  # orphan count
        ]

        counts = get_database_counts()

        assert counts.document_count == 0
        assert counts.embedding_count == 8
        assert counts.orphan_count == 8

    def test_get_counts_database_error(self, mock_db_cursor, mock_cursor):
        """Test handling database query errors."""
        mock_cursor.execute.side_effect = Exception("Connection lost")

        with pytest.raises(Exception) as exc_info:
            get_database_counts()

        assert "Connection lost" in str(exc_info.value)


class TestDeleteOrphanedEmbeddings:
    """Tests for delete_orphaned_embeddings()."""

    def test_delete_orphans_success(self, mock_db_cursor, mock_cursor):
        """Test successfully deleting orphaned embeddings."""
        mock_cursor.rowcount = 8

        deleted = delete_orphaned_embeddings()

        assert deleted == 8
        mock_cursor.execute.assert_called_once_with(
            "DELETE FROM data_embeddings WHERE document_id IS NULL"
        )

    def test_delete_orphans_none_exist(self, mock_db_cursor, mock_cursor):
        """Test deleting when no orphans exist."""
        mock_cursor.rowcount = 0

        deleted = delete_orphaned_embeddings()

        assert deleted == 0

    def test_delete_orphans_database_error(self, mock_db_cursor, mock_cursor):
        """Test handling database errors during orphan deletion."""
        mock_cursor.execute.side_effect = Exception("Permission denied")

        with pytest.raises(Exception) as exc_info:
            delete_orphaned_embeddings()

        assert "Permission denied" in str(exc_info.value)


class TestResetDatabase:
    """Tests for reset_database()."""

    def test_reset_success_with_orphans(self, mock_db_cursor, mock_cursor):
        """Test successful reset with orphan deletion."""
        # Mock get_database_counts
        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.return_value = DatabaseCounts(
                document_count=45,
                embedding_count=234,
                orphan_count=8,
            )

            # Mock DELETE operations
            mock_cursor.execute.side_effect = [
                None,  # DELETE FROM documents
                None,  # SELECT COUNT(*) to verify
                None,  # DELETE orphans
            ]
            mock_cursor.rowcount = 45  # documents deleted
            mock_cursor.fetchone.return_value = [0]  # no embeddings remaining

            result = reset_database(delete_orphans=True)

        assert result.success is True
        assert result.documents_deleted == 45
        assert result.embeddings_deleted == 234
        assert result.orphans_deleted == 0  # All cleaned up by CASCADE
        assert result.duration_seconds > 0
        assert result.error is None

    def test_reset_success_without_orphan_deletion(self, mock_db_cursor, mock_cursor):
        """Test reset without orphan deletion option."""
        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.return_value = DatabaseCounts(
                document_count=10,
                embedding_count=50,
                orphan_count=0,
            )

            mock_cursor.rowcount = 10
            mock_cursor.fetchone.return_value = [0]

            result = reset_database(delete_orphans=False)

        assert result.success is True
        assert result.documents_deleted == 10
        assert result.orphans_deleted == 0

    def test_reset_with_remaining_orphans(self, mock_db_cursor):
        """Test reset that cleans up orphaned embeddings."""
        # Create separate mock cursor for this test
        cursor_mock = MagicMock()
        mock_db_cursor.return_value.__enter__ = Mock(return_value=cursor_mock)

        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.return_value = DatabaseCounts(
                document_count=45,
                embedding_count=242,  # 234 + 8 orphans
                orphan_count=8,
            )

            # Track rowcount values for each DELETE operation
            rowcount_values = [45, 8]  # documents deleted, then orphans deleted
            rowcount_index = [0]

            def get_rowcount():
                val = rowcount_values[min(rowcount_index[0], len(rowcount_values) - 1)]
                rowcount_index[0] += 1
                return val

            type(cursor_mock).rowcount = property(lambda self: get_rowcount())

            # Remaining embeddings after CASCADE: 8 orphans
            cursor_mock.fetchone.return_value = [8]

            result = reset_database(delete_orphans=True)

        assert result.success is True
        assert result.documents_deleted == 45
        assert result.orphans_deleted == 8

    def test_reset_empty_database(self, mock_db_cursor, mock_cursor):
        """Test reset on empty database."""
        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.return_value = DatabaseCounts(
                document_count=0,
                embedding_count=0,
                orphan_count=0,
            )

            mock_cursor.rowcount = 0
            mock_cursor.fetchone.return_value = [0]

            result = reset_database()

        assert result.success is True
        assert result.documents_deleted == 0
        assert result.embeddings_deleted == 0
        assert result.orphans_deleted == 0

    def test_reset_database_error(self, mock_db_cursor, mock_cursor):
        """Test handling database errors during reset."""
        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.side_effect = Exception("Connection failed")

            result = reset_database()

        assert result.success is False
        assert result.documents_deleted == 0
        assert result.embeddings_deleted == 0
        assert result.orphans_deleted == 0
        assert "Connection failed" in result.error

    def test_reset_cascade_behavior(self, mock_db_cursor, mock_cursor):
        """Test that CASCADE delete is working correctly."""
        with patch("src.db.reset.get_database_counts") as mock_get_counts:
            mock_get_counts.return_value = DatabaseCounts(
                document_count=45,
                embedding_count=234,
                orphan_count=0,
            )

            mock_cursor.rowcount = 45
            # After DELETE, no embeddings remain (CASCADE worked perfectly)
            mock_cursor.fetchone.return_value = [0]

            result = reset_database()

        # Verify documents were deleted
        assert result.documents_deleted == 45
        # All embeddings removed by CASCADE
        assert result.embeddings_deleted == 234
        # No orphans needed deletion
        assert result.orphans_deleted == 0


class TestResetResult:
    """Tests for ResetResult dataclass."""

    def test_reset_result_creation(self):
        """Test creating ResetResult with all fields."""
        result = ResetResult(
            success=True,
            documents_deleted=45,
            embeddings_deleted=234,
            orphans_deleted=8,
            duration_seconds=1.23,
            error=None,
        )

        assert result.success is True
        assert result.documents_deleted == 45
        assert result.embeddings_deleted == 234
        assert result.orphans_deleted == 8
        assert result.duration_seconds == 1.23
        assert result.error is None

    def test_reset_result_with_error(self):
        """Test creating ResetResult with error."""
        result = ResetResult(
            success=False,
            documents_deleted=0,
            embeddings_deleted=0,
            orphans_deleted=0,
            duration_seconds=0.5,
            error="Database connection failed",
        )

        assert result.success is False
        assert result.error == "Database connection failed"


class TestDatabaseCounts:
    """Tests for DatabaseCounts dataclass."""

    def test_database_counts_creation(self):
        """Test creating DatabaseCounts."""
        counts = DatabaseCounts(
            document_count=45,
            embedding_count=234,
            orphan_count=8,
        )

        assert counts.document_count == 45
        assert counts.embedding_count == 234
        assert counts.orphan_count == 8
