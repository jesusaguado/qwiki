"""Tests for database health check module."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from psycopg2 import OperationalError

from src.db.health import (
    HealthStatus,
    HealthCheckResult,
    check_database_health,
    check_connection,
    check_pgvector_extension,
    check_tables_exist,
    validate_schema,
    validate_documents_table,
    validate_embeddings_table,
    validate_indexes,
    check_data_integrity
)


class TestHealthCheckResult:
    """Test HealthCheckResult dataclass."""

    def test_health_check_result_creation(self):
        result = HealthCheckResult(
            status=HealthStatus.HEALTHY,
            message="All good",
            details={"test": "value"},
            can_proceed=True,
            suggested_action="Do something"
        )
        assert result.status == HealthStatus.HEALTHY
        assert result.message == "All good"
        assert result.details == {"test": "value"}
        assert result.can_proceed is True
        assert result.suggested_action == "Do something"

    def test_health_check_result_defaults(self):
        result = HealthCheckResult(
            status=HealthStatus.HEALTHY,
            message="All good"
        )
        assert result.details == {}
        assert result.can_proceed is True
        assert result.suggested_action is None


class TestCheckConnection:
    """Test database connection check."""

    @patch('src.db.health.psycopg2.connect')
    @patch('src.db.health.config')
    def test_check_connection_success(self, mock_config, mock_connect):
        mock_config.DB_NAME = "test_db"
        mock_config.DB_USER = "test_user"
        mock_config.DB_PASSWORD = "test_pass"
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        conn = check_connection()

        assert conn is mock_conn
        mock_connect.assert_called_once_with(
            dbname="test_db",
            user="test_user",
            password="test_pass",
            host="localhost",
            port="5432",
            connect_timeout=5
        )

    @patch('src.db.health.psycopg2.connect')
    @patch('src.db.health.config')
    def test_check_connection_failure(self, mock_config, mock_connect):
        mock_config.DB_NAME = "test_db"
        mock_config.DB_USER = "test_user"
        mock_config.DB_PASSWORD = "test_pass"
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_connect.side_effect = OperationalError("Connection refused")

        conn = check_connection()

        assert conn is None


class TestCheckPgvectorExtension:
    """Test pgvector extension check."""

    def test_pgvector_installed(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = ("0.5.0",)

        result = check_pgvector_extension(mock_conn)

        assert result["installed"] is True
        assert result["version"] == "0.5.0"

    def test_pgvector_not_installed(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None

        result = check_pgvector_extension(mock_conn)

        assert result["installed"] is False
        assert result["version"] is None

    def test_pgvector_check_error(self):
        mock_conn = MagicMock()
        mock_conn.cursor.side_effect = Exception("Database error")

        result = check_pgvector_extension(mock_conn)

        assert result["installed"] is False
        assert result["version"] is None


class TestCheckTablesExist:
    """Test table existence check."""

    def test_all_tables_exist(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [(True,), (True,)]

        result = check_tables_exist(mock_conn)

        assert result["data_embeddings"] is True
        assert result["documents"] is True

    def test_no_tables_exist(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [(False,), (False,)]

        result = check_tables_exist(mock_conn)

        assert result["data_embeddings"] is False
        assert result["documents"] is False

    def test_partial_tables_exist(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [(True,), (False,)]

        result = check_tables_exist(mock_conn)

        assert result["data_embeddings"] is True
        assert result["documents"] is False

    def test_check_tables_error(self):
        mock_conn = MagicMock()
        mock_conn.cursor.side_effect = Exception("Database error")

        result = check_tables_exist(mock_conn)

        assert result["data_embeddings"] is False
        assert result["documents"] is False


class TestValidateDocumentsTable:
    """Test documents table schema validation."""

    def test_valid_documents_table(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("id", "uuid"),
            ("file_path", "text"),
            ("file_name", "text"),
            ("content_hash", "text"),
            ("file_size", "bigint"),
            ("last_modified", "timestamp without time zone"),
            ("indexed_at", "timestamp without time zone"),
            ("last_queried_at", "timestamp without time zone"),
            ("chunk_count", "integer"),
            ("status", "text"),
            ("created_at", "timestamp without time zone")
        ]

        issues = validate_documents_table(mock_conn)

        assert issues == []

    def test_missing_column(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("id", "uuid"),
            ("file_path", "text"),
            # Missing other columns
        ]

        issues = validate_documents_table(mock_conn)

        assert len(issues) > 0
        assert any("missing column" in issue for issue in issues)

    def test_wrong_column_type(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("id", "uuid"),
            ("file_path", "text"),
            ("file_name", "text"),
            ("content_hash", "text"),
            ("file_size", "integer"),  # Wrong type (should be bigint)
            ("last_modified", "timestamp without time zone"),
            ("indexed_at", "timestamp without time zone"),
            ("last_queried_at", "timestamp without time zone"),
            ("chunk_count", "integer"),
            ("status", "text"),
            ("created_at", "timestamp without time zone")
        ]

        issues = validate_documents_table(mock_conn)

        assert len(issues) > 0
        assert any("wrong type" in issue and "file_size" in issue for issue in issues)


class TestValidateEmbeddingsTable:
    """Test data_embeddings table schema validation."""

    def test_valid_embeddings_table(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("id", "bigint"),
            ("text", "character varying"),
            ("metadata_", "json"),
            ("node_id", "character varying"),
            ("embedding", "USER-DEFINED"),
            ("document_id", "uuid")
        ]

        issues = validate_embeddings_table(mock_conn)

        assert issues == []

    def test_missing_document_id_column(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("id", "bigint"),
            ("text", "character varying"),
            ("metadata_", "json"),
            ("node_id", "character varying"),
            ("embedding", "USER-DEFINED"),
            # Missing document_id
        ]

        issues = validate_embeddings_table(mock_conn)

        assert len(issues) > 0
        assert any("missing column: document_id" in issue for issue in issues)


class TestValidateIndexes:
    """Test index validation."""

    def test_all_indexes_exist(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("idx_documents_hash",),
            ("idx_documents_path",),
            ("idx_documents_status",),
            ("idx_embeddings_doc",)
        ]

        tables = {"documents": True, "data_embeddings": True}
        issues = validate_indexes(mock_conn, tables)

        assert issues == []

    def test_missing_indexes(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = [
            ("idx_documents_hash",),
            # Missing other indexes
        ]

        tables = {"documents": True, "data_embeddings": True}
        issues = validate_indexes(mock_conn, tables)

        assert len(issues) > 0
        assert any("Missing index" in issue for issue in issues)

    def test_no_tables_no_required_indexes(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchall.return_value = []

        tables = {"documents": False, "data_embeddings": False}
        issues = validate_indexes(mock_conn, tables)

        assert issues == []


class TestCheckDataIntegrity:
    """Test data integrity checks."""

    def test_no_integrity_issues(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        # All queries return 0 issues
        mock_cursor.fetchone.side_effect = [(0,), (0,)]
        mock_cursor.fetchall.return_value = []

        warnings = check_data_integrity(mock_conn)

        assert warnings == []

    def test_orphaned_chunks_warning(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        # 10 orphaned chunks
        mock_cursor.fetchone.side_effect = [(10,), (0,)]
        mock_cursor.fetchall.return_value = []

        warnings = check_data_integrity(mock_conn)

        assert len(warnings) > 0
        assert any("orphaned chunks" in warning for warning in warnings)

    def test_zero_chunk_documents_warning(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        # 5 documents with zero chunks
        mock_cursor.fetchone.side_effect = [(0,), (5,)]
        mock_cursor.fetchall.return_value = []

        warnings = check_data_integrity(mock_conn)

        assert len(warnings) > 0
        assert any("zero chunks" in warning for warning in warnings)

    def test_chunk_count_mismatches(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_cursor.fetchone.side_effect = [(0,), (0,)]
        # Some mismatched documents
        mock_cursor.fetchall.return_value = [
            ("uuid1", "/path/file1.md", 3, 5),
            ("uuid2", "/path/file2.md", 2, 1)
        ]

        warnings = check_data_integrity(mock_conn)

        assert len(warnings) > 0
        assert any("chunk_count mismatches" in warning for warning in warnings)


class TestCheckDatabaseHealth:
    """Test full health check flow."""

    @patch('src.db.health.check_connection')
    def test_connection_failure(self, mock_check_conn):
        mock_check_conn.return_value = None

        result = check_database_health()

        assert result.status == HealthStatus.UNHEALTHY
        assert "Cannot connect" in result.message
        assert result.can_proceed is False
        assert result.suggested_action is not None

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    def test_pgvector_not_installed(self, mock_pgvector, mock_check_conn):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": False, "version": None}

        result = check_database_health()

        assert result.status == HealthStatus.UNHEALTHY
        assert "pgvector" in result.message
        assert result.can_proceed is False

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    @patch('src.db.health.check_tables_exist')
    def test_not_initialized(self, mock_tables, mock_pgvector, mock_check_conn):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": True, "version": "0.5.0"}
        mock_tables.return_value = {"data_embeddings": False, "documents": False}

        result = check_database_health()

        assert result.status == HealthStatus.NOT_INITIALIZED
        assert "not initialized" in result.message
        assert result.can_proceed is False
        assert "qwiki setup" in result.suggested_action

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    @patch('src.db.health.check_tables_exist')
    def test_partially_initialized(self, mock_tables, mock_pgvector, mock_check_conn):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": True, "version": "0.5.0"}
        mock_tables.return_value = {"data_embeddings": True, "documents": False}

        result = check_database_health()

        assert result.status == HealthStatus.PARTIALLY_INITIALIZED
        assert "documents table missing" in result.message
        assert result.can_proceed is False

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    @patch('src.db.health.check_tables_exist')
    @patch('src.db.health.validate_schema')
    @patch('src.db.health.check_data_integrity')
    def test_healthy_database(
        self,
        mock_integrity,
        mock_validate,
        mock_tables,
        mock_pgvector,
        mock_check_conn
    ):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": True, "version": "0.5.0"}
        mock_tables.return_value = {"data_embeddings": True, "documents": True}
        mock_validate.return_value = []  # No schema issues
        mock_integrity.return_value = []  # No warnings

        result = check_database_health()

        assert result.status == HealthStatus.HEALTHY
        assert "healthy and ready" in result.message
        assert result.can_proceed is True

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    @patch('src.db.health.check_tables_exist')
    @patch('src.db.health.validate_schema')
    def test_degraded_schema_issues(
        self,
        mock_validate,
        mock_tables,
        mock_pgvector,
        mock_check_conn
    ):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": True, "version": "0.5.0"}
        mock_tables.return_value = {"data_embeddings": True, "documents": True}
        mock_validate.return_value = ["Missing index: idx_test"]

        result = check_database_health()

        assert result.status == HealthStatus.DEGRADED
        assert "Schema has issues" in result.message
        assert result.can_proceed is True
        assert "migration" in result.suggested_action

    @patch('src.db.health.check_connection')
    @patch('src.db.health.check_pgvector_extension')
    @patch('src.db.health.check_tables_exist')
    @patch('src.db.health.validate_schema')
    @patch('src.db.health.check_data_integrity')
    def test_degraded_data_warnings(
        self,
        mock_integrity,
        mock_validate,
        mock_tables,
        mock_pgvector,
        mock_check_conn
    ):
        mock_conn = MagicMock()
        mock_conn.close = Mock()
        mock_check_conn.return_value = mock_conn
        mock_pgvector.return_value = {"installed": True, "version": "0.5.0"}
        mock_tables.return_value = {"data_embeddings": True, "documents": True}
        mock_validate.return_value = []
        mock_integrity.return_value = ["Found 5 orphaned chunks"]

        result = check_database_health()

        assert result.status == HealthStatus.DEGRADED
        assert "has warnings" in result.message
        assert result.can_proceed is True
