"""Database bootstrap and setup module."""

import logging
from dataclasses import dataclass
from typing import Optional

import psycopg2
from psycopg2.extensions import connection as Connection

from src.config import config
from src.db.health import check_database_health, HealthStatus

logger = logging.getLogger(__name__)


@dataclass
class BootstrapResult:
    """Result of a database bootstrap operation."""

    success: bool
    message: str
    error: Optional[str] = None
    suggestion: Optional[str] = None
    duration_seconds: Optional[float] = None


def run_bootstrap(force: bool = False, verbose: bool = False) -> BootstrapResult:
    """
    Execute database bootstrap process.

    Creates all required tables, indexes, and extensions for qwiki.
    Safe to run multiple times (idempotent).

    Args:
        force: If True, drop and recreate existing tables
        verbose: If True, print progress messages

    Returns:
        BootstrapResult with success status and details
    """
    import time
    start_time = time.time()

    try:
        # Step 1: Check connection
        if verbose:
            print("[1/5] Checking database connection...")

        conn = _check_connection()
        if not conn:
            return BootstrapResult(
                success=False,
                message="Bootstrap failed: cannot connect to database",
                error="Cannot connect to database",
                suggestion="Start PostgreSQL: docker-compose up -d"
            )

        if verbose:
            print(f"  ✓ Connected to PostgreSQL at {config.DB_HOST}:{config.DB_PORT}")

        # Step 2: Verify pgvector extension
        if verbose:
            print("\n[2/5] Verifying pgvector extension...")

        pgvector_version = _ensure_pgvector_extension(conn)
        if not pgvector_version:
            conn.close()
            return BootstrapResult(
                success=False,
                message="Bootstrap failed: pgvector extension not available",
                error="pgvector extension not available",
                suggestion="Use ankane/pgvector Docker image: docker-compose down && docker-compose up -d with image: ankane/pgvector:latest"
            )

        if verbose:
            print(f"  ✓ pgvector extension is installed (version {pgvector_version})")

        # Step 3: Create documents table
        if verbose:
            print("\n[3/5] Creating documents table...")

        documents_result = _create_documents_table(conn, force=force)
        if verbose:
            print(f"  ✓ {documents_result}")

        # Step 4: Update data_embeddings table
        if verbose:
            print("\n[4/5] Updating data_embeddings table...")

        embeddings_result = _update_embeddings_table(conn)
        if verbose:
            print(f"  {embeddings_result}")

        # Step 5: Create indexes
        if verbose:
            print("\n[5/5] Creating indexes...")

        index_results = _create_indexes(conn)
        if verbose:
            for result in index_results:
                print(f"  {result}")

        conn.close()

        # Final health check
        if verbose:
            print("\nRunning health check...")

        health = check_database_health()

        if verbose:
            if health.status == HealthStatus.HEALTHY:
                print("  ✓ Database is healthy and ready")
            else:
                print(f"  ! Health check status: {health.status.value}")
                if health.message:
                    print(f"    {health.message}")

        duration = time.time() - start_time

        return BootstrapResult(
            success=True,
            message="Bootstrap completed successfully",
            duration_seconds=duration
        )

    except Exception as e:
        logger.exception("Bootstrap failed with exception")
        duration = time.time() - start_time
        return BootstrapResult(
            success=False,
            message="Bootstrap failed with exception",
            error=str(e),
            suggestion="Check database logs for details",
            duration_seconds=duration
        )


def _check_connection() -> Optional[Connection]:
    """
    Verify database connection.

    Returns:
        Database connection if successful, None otherwise
    """
    try:
        conn = psycopg2.connect(
            dbname=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASSWORD,
            host=config.DB_HOST,
            port=config.DB_PORT,
            connect_timeout=5
        )
        logger.info("Database connection successful")
        return conn
    except psycopg2.OperationalError as e:
        logger.error(f"Database connection failed: {e}")
        return None


def _ensure_pgvector_extension(conn: Connection) -> Optional[str]:
    """
    Install pgvector extension if not present.

    Args:
        conn: Database connection

    Returns:
        pgvector version string if successful, None otherwise
    """
    try:
        cursor = conn.cursor()

        # Try to create extension (idempotent)
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()

        # Get version
        cursor.execute("""
            SELECT extversion
            FROM pg_extension
            WHERE extname = 'vector';
        """)
        result = cursor.fetchone()
        cursor.close()

        if result:
            version = result[0]
            logger.info(f"pgvector extension available (version {version})")
            return version
        else:
            logger.error("pgvector extension not found after creation attempt")
            return None

    except psycopg2.Error as e:
        logger.error(f"Failed to install pgvector extension: {e}")
        conn.rollback()
        return None


# TODO: this should probably be the last version of the create table from schema
#   and migrations. Currently it's all over the place!
def _create_documents_table(conn: Connection, force: bool = False) -> str:
    """
    Create documents table.

    Args:
        conn: Database connection
        force: If True, drop existing table first

    Returns:
        Status message
    """
    cursor = conn.cursor()

    try:
        if force:
            cursor.execute("DROP TABLE IF EXISTS documents CASCADE;")
            logger.info("Dropped existing documents table")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id UUID PRIMARY KEY,
                file_path TEXT UNIQUE NOT NULL,
                file_name TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                file_size BIGINT NOT NULL,
                last_modified TIMESTAMP NOT NULL,
                indexed_at TIMESTAMP NOT NULL,
                last_queried_at TIMESTAMP,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TIMESTAMP DEFAULT NOW()
            );
        """)

        conn.commit()
        cursor.close()

        logger.info("Created documents table")
        return "documents table created"

    except psycopg2.Error as e:
        logger.error(f"Failed to create documents table: {e}")
        conn.rollback()
        cursor.close()
        raise


# TODO: same as before, multiplicity of places for table creation...
def _update_embeddings_table(conn: Connection) -> str:
    """
    Add document_id column to data_embeddings if missing.

    Args:
        conn: Database connection

    Returns:
        Status message
    """
    cursor = conn.cursor()

    try:
        # Check if data_embeddings table exists
        cursor.execute("""
            SELECT EXISTS (
                SELECT FROM pg_tables
                WHERE tablename = 'data_embeddings'
            );
        """)
        table_exists = cursor.fetchone()[0]

        if not table_exists:
            cursor.close()
            logger.info("data_embeddings table does not exist yet")
            return "! data_embeddings table does not exist yet (will be created by LlamaIndex on first indexing)"

        # Check if document_id column exists
        cursor.execute("""
            SELECT EXISTS (
                SELECT FROM information_schema.columns
                WHERE table_name = 'data_embeddings'
                AND column_name = 'document_id'
            );
        """)
        column_exists = cursor.fetchone()[0]

        if column_exists:
            cursor.close()
            logger.info("document_id column already exists in data_embeddings")
            return "✓ document_id column already exists in data_embeddings"

        # Add document_id column
        cursor.execute("""
            ALTER TABLE data_embeddings
            ADD COLUMN document_id UUID;
        """)

        # Add foreign key constraint
        cursor.execute("""
            ALTER TABLE data_embeddings
            ADD CONSTRAINT fk_document
                FOREIGN KEY (document_id)
                REFERENCES documents(id)
                ON DELETE CASCADE;
        """)

        conn.commit()
        cursor.close()

        logger.info("Added document_id column to data_embeddings")
        return "✓ Added document_id column and foreign key to data_embeddings"

    except psycopg2.Error as e:
        logger.error(f"Failed to update data_embeddings table: {e}")
        conn.rollback()
        cursor.close()
        raise


def _create_indexes(conn: Connection) -> list[str]:
    """
    Create all required indexes.

    Args:
        conn: Database connection

    Returns:
        List of status messages for each index
    """
    cursor = conn.cursor()
    results = []

    # Documents table indexes
    indexes = [
        ("idx_documents_hash", "documents", "content_hash"),
        ("idx_documents_path", "documents", "file_path"),
        ("idx_documents_status", "documents", "status"),
    ]

    # Check if data_embeddings table exists for its index
    cursor.execute("""
        SELECT EXISTS (
            SELECT FROM pg_tables
            WHERE tablename = 'data_embeddings'
        );
    """)
    embeddings_exists = cursor.fetchone()[0]

    if embeddings_exists:
        # Check if document_id column exists
        cursor.execute("""
            SELECT EXISTS (
                SELECT FROM information_schema.columns
                WHERE table_name = 'data_embeddings'
                AND column_name = 'document_id'
            );
        """)
        if cursor.fetchone()[0]:
            indexes.append(("idx_embeddings_doc", "data_embeddings", "document_id"))

    try:
        for index_name, table_name, column_name in indexes:
            cursor.execute(f"""
                CREATE INDEX IF NOT EXISTS {index_name}
                ON {table_name}({column_name});
            """)
            results.append(f"✓ Created index: {index_name}")
            logger.info(f"Created index: {index_name}")

        conn.commit()
        cursor.close()
        return results

    except psycopg2.Error as e:
        logger.error(f"Failed to create indexes: {e}")
        conn.rollback()
        cursor.close()
        raise
