"""Tests for database bootstrap module."""

import pytest
from unittest.mock import Mock, patch, MagicMock, call
from psycopg2 import OperationalError, Error

from src.db.bootstrap import (
    BootstrapResult,
    run_bootstrap,
    _check_connection,
    _ensure_pgvector_extension,
    _create_documents_table,
    _update_embeddings_table,
    _create_indexes
)


class TestBootstrapResult:
    """Test BootstrapResult dataclass."""

    def test_bootstrap_result_success(self):
        result = BootstrapResult(
            success=True,
            message="Done",
            duration_seconds=1.5
        )
        assert result.success is True
        assert result.message == "Done"
        assert result.error is None
        assert result.suggestion is None
        assert result.duration_seconds == 1.5

    def test_bootstrap_result_failure(self):
        result = BootstrapResult(
            success=False,
            message="Bootstrap failed",
            error="Connection failed",
            suggestion="Start database"
        )
        assert result.success is False
        assert result.message == "Bootstrap failed"
        assert result.error == "Connection failed"
        assert result.suggestion == "Start database"


class TestCheckConnection:
    """Test database connection check."""

    @patch('src.db.bootstrap.psycopg2.connect')
    @patch('src.db.bootstrap.config')
    def test_check_connection_success(self, mock_config, mock_connect):
        mock_config.DB_NAME = "test_db"
        mock_config.DB_USER = "test_user"
        mock_config.DB_PASSWORD = "test_pass"
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        conn = _check_connection()

        assert conn is mock_conn
        mock_connect.assert_called_once_with(
            dbname="test_db",
            user="test_user",
            password="test_pass",
            host="localhost",
            port="5432",
            connect_timeout=5
        )

    @patch('src.db.bootstrap.psycopg2.connect')
    @patch('src.db.bootstrap.config')
    def test_check_connection_failure(self, mock_config, mock_connect):
        mock_config.DB_NAME = "test_db"
        mock_config.DB_USER = "test_user"
        mock_config.DB_PASSWORD = "test_pass"
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_connect.side_effect = OperationalError("Connection refused")

        conn = _check_connection()

        assert conn is None


class TestEnsurePgvectorExtension:
    """Test pgvector extension installation."""

    def test_ensure_pgvector_success(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchone.return_value = ("0.5.0",)

        version = _ensure_pgvector_extension(mock_conn)

        assert version == "0.5.0"
        assert mock_cursor.execute.call_count == 2
        mock_cursor.execute.assert_any_call("CREATE EXTENSION IF NOT EXISTS vector;")
        mock_conn.commit.assert_called_once()

    def test_ensure_pgvector_not_available(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchone.return_value = None

        version = _ensure_pgvector_extension(mock_conn)

        assert version is None

    def test_ensure_pgvector_creation_fails(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.execute.side_effect = Error("Extension not available")

        version = _ensure_pgvector_extension(mock_conn)

        assert version is None
        mock_conn.rollback.assert_called_once()


class TestCreateDocumentsTable:
    """Test documents table creation."""

    def test_create_documents_table_normal(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        result = _create_documents_table(mock_conn, force=False)

        assert result == "documents table created"
        mock_cursor.execute.assert_called_once()
        assert "CREATE TABLE IF NOT EXISTS documents" in mock_cursor.execute.call_args[0][0]
        mock_conn.commit.assert_called_once()
        mock_cursor.close.assert_called_once()

    def test_create_documents_table_force(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        result = _create_documents_table(mock_conn, force=True)

        assert result == "documents table created"
        assert mock_cursor.execute.call_count == 2
        # First call should be DROP TABLE
        assert "DROP TABLE IF EXISTS documents CASCADE" in mock_cursor.execute.call_args_list[0][0][0]
        # Second call should be CREATE TABLE
        assert "CREATE TABLE IF NOT EXISTS documents" in mock_cursor.execute.call_args_list[1][0][0]
        mock_conn.commit.assert_called_once()

    def test_create_documents_table_failure(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.execute.side_effect = Error("Permission denied")

        with pytest.raises(Error):
            _create_documents_table(mock_conn)

        mock_conn.rollback.assert_called_once()
        mock_cursor.close.assert_called_once()


class TestUpdateEmbeddingsTable:
    """Test data_embeddings table update."""

    def test_update_embeddings_table_does_not_exist(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # Table does not exist
        mock_cursor.fetchone.return_value = (False,)

        result = _update_embeddings_table(mock_conn)

        assert "does not exist yet" in result
        assert "!" in result
        mock_cursor.close.assert_called_once()

    def test_update_embeddings_table_column_exists(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # Table exists, column exists
        mock_cursor.fetchone.side_effect = [(True,), (True,)]

        result = _update_embeddings_table(mock_conn)

        assert "already exists" in result
        assert "✓" in result
        mock_cursor.close.assert_called_once()

    def test_update_embeddings_table_add_column(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # Table exists, column does not exist
        mock_cursor.fetchone.side_effect = [(True,), (False,)]

        result = _update_embeddings_table(mock_conn)

        assert "Added document_id column" in result
        assert "✓" in result
        # Should have called ALTER TABLE twice (add column + add constraint)
        assert mock_cursor.execute.call_count == 4  # 2 checks + 2 alters
        mock_conn.commit.assert_called_once()

    def test_update_embeddings_table_failure(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # Table exists, column does not exist
        mock_cursor.fetchone.side_effect = [(True,), (False,)]
        # But ALTER fails
        mock_cursor.execute.side_effect = [
            None,  # First check (table exists)
            None,  # Second check (column doesn't exist)
            Error("Permission denied")  # ALTER fails
        ]

        with pytest.raises(Error):
            _update_embeddings_table(mock_conn)

        mock_conn.rollback.assert_called_once()


class TestCreateIndexes:
    """Test index creation."""

    def test_create_indexes_no_embeddings_table(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # data_embeddings does not exist
        mock_cursor.fetchone.return_value = (False,)

        results = _create_indexes(mock_conn)

        # Should create 3 indexes on documents table
        assert len(results) == 3
        assert all("✓" in r for r in results)
        assert "idx_documents_hash" in results[0]
        assert "idx_documents_path" in results[1]
        assert "idx_documents_status" in results[2]
        mock_conn.commit.assert_called_once()

    def test_create_indexes_with_embeddings_table(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # data_embeddings exists and has document_id column
        mock_cursor.fetchone.side_effect = [(True,), (True,)]

        results = _create_indexes(mock_conn)

        # Should create 4 indexes (3 on documents + 1 on embeddings)
        assert len(results) == 4
        assert all("✓" in r for r in results)
        assert "idx_embeddings_doc" in results[3]
        mock_conn.commit.assert_called_once()

    def test_create_indexes_embeddings_no_column(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        # data_embeddings exists but document_id column doesn't
        mock_cursor.fetchone.side_effect = [(True,), (False,)]

        results = _create_indexes(mock_conn)

        # Should only create 3 indexes on documents table
        assert len(results) == 3

    def test_create_indexes_failure(self):
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value = mock_cursor
        mock_cursor.fetchone.return_value = (False,)
        # First index succeeds, second fails
        mock_cursor.execute.side_effect = [
            None,  # Check embeddings table
            None,  # First index
            Error("Index creation failed")  # Second index
        ]

        with pytest.raises(Error):
            _create_indexes(mock_conn)

        mock_conn.rollback.assert_called_once()


class TestRunBootstrap:
    """Test full bootstrap process."""

    @patch('src.db.bootstrap.check_database_health')
    @patch('src.db.bootstrap._create_indexes')
    @patch('src.db.bootstrap._update_embeddings_table')
    @patch('src.db.bootstrap._create_documents_table')
    @patch('src.db.bootstrap._ensure_pgvector_extension')
    @patch('src.db.bootstrap._check_connection')
    @patch('src.db.bootstrap.config')
    def test_run_bootstrap_success(
        self,
        mock_config,
        mock_check_conn,
        mock_ensure_pgvector,
        mock_create_docs,
        mock_update_emb,
        mock_create_idx,
        mock_health
    ):
        # Setup mocks
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_check_conn.return_value = mock_conn
        mock_ensure_pgvector.return_value = "0.5.0"
        mock_create_docs.return_value = "documents table created"
        mock_update_emb.return_value = "✓ Added document_id column"
        mock_create_idx.return_value = ["✓ idx_1", "✓ idx_2", "✓ idx_3"]

        from src.db.health import HealthStatus, HealthCheckResult
        mock_health.return_value = HealthCheckResult(
            status=HealthStatus.HEALTHY,
            message="All good"
        )

        # Run bootstrap
        result = run_bootstrap(verbose=False)

        # Verify result
        assert result.success is True
        assert result.message == "Bootstrap completed successfully"
        assert result.error is None
        assert result.duration_seconds is not None
        assert result.duration_seconds > 0

        # Verify all steps were called
        mock_check_conn.assert_called_once()
        mock_ensure_pgvector.assert_called_once_with(mock_conn)
        mock_create_docs.assert_called_once_with(mock_conn, force=False)
        mock_update_emb.assert_called_once_with(mock_conn)
        mock_create_idx.assert_called_once_with(mock_conn)
        mock_health.assert_called_once()
        mock_conn.close.assert_called_once()

    @patch('src.db.bootstrap._check_connection')
    def test_run_bootstrap_connection_failure(self, mock_check_conn):
        mock_check_conn.return_value = None

        result = run_bootstrap(verbose=False)

        assert result.success is False
        assert result.error == "Cannot connect to database"
        assert "docker-compose up" in result.suggestion

    @patch('src.db.bootstrap._ensure_pgvector_extension')
    @patch('src.db.bootstrap._check_connection')
    @patch('src.db.bootstrap.config')
    def test_run_bootstrap_pgvector_failure(
        self,
        mock_config,
        mock_check_conn,
        mock_ensure_pgvector
    ):
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_check_conn.return_value = mock_conn
        mock_ensure_pgvector.return_value = None

        result = run_bootstrap(verbose=False)

        assert result.success is False
        assert result.error == "pgvector extension not available"
        assert "ankane/pgvector" in result.suggestion
        mock_conn.close.assert_called_once()

    @patch('src.db.bootstrap._create_documents_table')
    @patch('src.db.bootstrap._ensure_pgvector_extension')
    @patch('src.db.bootstrap._check_connection')
    @patch('src.db.bootstrap.config')
    def test_run_bootstrap_exception_handling(
        self,
        mock_config,
        mock_check_conn,
        mock_ensure_pgvector,
        mock_create_docs
    ):
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_check_conn.return_value = mock_conn
        mock_ensure_pgvector.return_value = "0.5.0"
        mock_create_docs.side_effect = Exception("Unexpected error")

        result = run_bootstrap(verbose=False)

        assert result.success is False
        assert "Unexpected error" in result.error
        assert "Check database logs" in result.suggestion
        assert result.duration_seconds is not None

    @patch('src.db.bootstrap.check_database_health')
    @patch('src.db.bootstrap._create_indexes')
    @patch('src.db.bootstrap._update_embeddings_table')
    @patch('src.db.bootstrap._create_documents_table')
    @patch('src.db.bootstrap._ensure_pgvector_extension')
    @patch('src.db.bootstrap._check_connection')
    @patch('src.db.bootstrap.config')
    def test_run_bootstrap_with_force(
        self,
        mock_config,
        mock_check_conn,
        mock_ensure_pgvector,
        mock_create_docs,
        mock_update_emb,
        mock_create_idx,
        mock_health
    ):
        # Setup mocks
        mock_config.DB_HOST = "localhost"
        mock_config.DB_PORT = "5432"

        mock_conn = MagicMock()
        mock_check_conn.return_value = mock_conn
        mock_ensure_pgvector.return_value = "0.5.0"
        mock_create_docs.return_value = "documents table created"
        mock_update_emb.return_value = "✓ Added document_id column"
        mock_create_idx.return_value = ["✓ idx_1"]

        from src.db.health import HealthStatus, HealthCheckResult
        mock_health.return_value = HealthCheckResult(
            status=HealthStatus.HEALTHY,
            message="All good"
        )

        # Run bootstrap with force=True
        result = run_bootstrap(force=True, verbose=False)

        assert result.success is True
        # Verify force was passed to create_documents_table
        mock_create_docs.assert_called_once_with(mock_conn, force=True)
