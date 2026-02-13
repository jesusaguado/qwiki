"""Database health check and validation module."""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import psycopg2
from psycopg2.extensions import connection as Connection

from src.config import config

logger = logging.getLogger(__name__)


class HealthStatus(Enum):
    """Database health status levels."""

    HEALTHY = "healthy"
    NOT_INITIALIZED = "not_initialized"
    PARTIALLY_INITIALIZED = "partially_initialized"
    UNHEALTHY = "unhealthy"
    DEGRADED = "degraded"


@dataclass
class HealthCheckResult:
    """Result of a database health check."""

    status: HealthStatus
    message: str
    details: dict = field(default_factory=dict)
    can_proceed: bool = True
    suggested_action: Optional[str] = None


def check_database_health() -> HealthCheckResult:
    """
    Run comprehensive database health check.

    Performs the following checks in order:
    1. Database connection
    2. pgvector extension
    3. Required tables existence
    4. Schema validation
    5. Data integrity (optional, non-blocking)

    Returns:
        HealthCheckResult with status and details
    """
    # Level 1: Connection check
    logger.debug("Health check: Testing database connection")
    conn = check_connection()
    if conn is None:
        return HealthCheckResult(
            status=HealthStatus.UNHEALTHY,
            message="Cannot connect to database",
            details={
                "error": "connection_failed",
                "host": f"{config.DB_HOST}:{config.DB_PORT}",
                "database": config.DB_NAME
            },
            can_proceed=False,
            suggested_action="Start PostgreSQL: docker-compose up -d"
        )

    try:
        # Level 2: Extension check
        logger.debug("Health check: Verifying pgvector extension")
        pgvector_info = check_pgvector_extension(conn)
        if not pgvector_info["installed"]:
            return HealthCheckResult(
                status=HealthStatus.UNHEALTHY,
                message="pgvector extension not installed",
                details={"error": "missing_extension"},
                can_proceed=False,
                suggested_action="Install pgvector: Use ankane/pgvector Docker image"
            )

        # Level 3: Tables existence check
        logger.debug("Health check: Checking required tables")
        tables = check_tables_exist(conn)

        if not tables["data_embeddings"] and not tables["documents"]:
            return HealthCheckResult(
                status=HealthStatus.NOT_INITIALIZED,
                message="Database not initialized for qwiki",
                details={
                    "missing_tables": ["data_embeddings", "documents"],
                    "pgvector_version": pgvector_info.get("version")
                },
                can_proceed=False,
                suggested_action="Run: qwiki setup"
            )

        if tables["data_embeddings"] and not tables["documents"]:
            return HealthCheckResult(
                status=HealthStatus.PARTIALLY_INITIALIZED,
                message="documents table missing",
                details={
                    "missing_tables": ["documents"],
                    "existing_tables": ["data_embeddings"],
                    "pgvector_version": pgvector_info.get("version")
                },
                can_proceed=False,
                suggested_action="Run: qwiki setup"
            )

        # Level 4: Schema validation
        logger.debug("Health check: Validating schema structure")
        schema_issues = validate_schema(conn, tables)
        if schema_issues:
            return HealthCheckResult(
                status=HealthStatus.DEGRADED,
                message="Schema has issues",
                details={
                    "issues": schema_issues,
                    "pgvector_version": pgvector_info.get("version")
                },
                can_proceed=True,
                suggested_action="Review schema and run migration if needed"
            )

        # Level 5: Data integrity (optional, non-blocking)
        logger.debug("Health check: Checking data integrity")
        warnings = check_data_integrity(conn)
        if warnings:
            return HealthCheckResult(
                status=HealthStatus.DEGRADED,
                message="Database is healthy but has warnings",
                details={
                    "warnings": warnings,
                    "pgvector_version": pgvector_info.get("version")
                },
                can_proceed=True,
                suggested_action=None
            )

        # All checks passed
        return HealthCheckResult(
            status=HealthStatus.HEALTHY,
            message="Database is healthy and ready",
            details={
                "pgvector_version": pgvector_info.get("version"),
                "tables": tables
            },
            can_proceed=True
        )

    finally:
        conn.close()


def check_connection() -> Optional[Connection]:
    """
    Check if we can connect to PostgreSQL.

    Returns:
        Connection object if successful, None otherwise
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
        logger.info("Successfully connected to PostgreSQL")
        return conn
    except psycopg2.OperationalError as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error connecting to database: {e}")
        return None


def check_pgvector_extension(conn: Connection) -> dict:
    """
    Check if pgvector extension is installed.

    Args:
        conn: Active database connection

    Returns:
        Dict with 'installed' (bool) and 'version' (str or None)
    """
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT installed_version
                FROM pg_available_extensions
                WHERE name = 'vector'
                """
            )
            result = cursor.fetchone()

            if result and result[0]:
                version = result[0]
                logger.info(f"pgvector extension installed: version {version}")
                return {"installed": True, "version": version}
            else:
                logger.warning("pgvector extension not installed")
                return {"installed": False, "version": None}

    except Exception as e:
        logger.error(f"Error checking pgvector extension: {e}")
        return {"installed": False, "version": None}


def check_tables_exist(conn: Connection) -> dict[str, bool]:
    """
    Check which required tables exist.

    Args:
        conn: Active database connection

    Returns:
        Dict mapping table names to existence boolean
    """
    required_tables = ["data_embeddings", "documents"]
    result = {}

    try:
        with conn.cursor() as cursor:
            for table_name in required_tables:
                cursor.execute(
                    """
                    SELECT EXISTS (
                        SELECT FROM pg_tables
                        WHERE tablename = %s
                    )
                    """,
                    (table_name,)
                )
                exists = cursor.fetchone()[0]
                result[table_name] = exists
                logger.debug(f"Table '{table_name}' exists: {exists}")

    except Exception as e:
        logger.error(f"Error checking table existence: {e}")
        # Return all False on error
        result = {table: False for table in required_tables}

    return result


def validate_schema(conn: Connection, tables: dict[str, bool]) -> list[str]:
    """
    Validate table schemas match expected structure.

    Args:
        conn: Active database connection
        tables: Dict of table existence from check_tables_exist()

    Returns:
        List of issue descriptions (empty if no issues)
    """
    issues = []

    try:
        # Validate documents table schema
        if tables.get("documents"):
            doc_issues = validate_documents_table(conn)
            issues.extend(doc_issues)

        # Validate data_embeddings table schema
        if tables.get("data_embeddings"):
            emb_issues = validate_embeddings_table(conn)
            issues.extend(emb_issues)

        # Check indexes
        if tables.get("documents") or tables.get("data_embeddings"):
            index_issues = validate_indexes(conn, tables)
            issues.extend(index_issues)

    except Exception as e:
        logger.error(f"Error validating schema: {e}")
        issues.append(f"Schema validation error: {str(e)}")

    return issues


def validate_documents_table(conn: Connection) -> list[str]:
    """Validate documents table structure."""
    issues = []
    required_columns = {
        "id": "uuid",
        "file_path": "text",
        "file_name": "text",
        "content_hash": "text",
        "file_size": "bigint",
        "last_modified": "timestamp without time zone",
        "indexed_at": "timestamp without time zone",
        "last_queried_at": "timestamp without time zone",
        "chunk_count": "integer",
        "status": "text",
        "created_at": "timestamp without time zone"
    }

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = 'documents'
                """
            )
            actual_columns = {row[0]: row[1] for row in cursor.fetchall()}

            for col_name, expected_type in required_columns.items():
                if col_name not in actual_columns:
                    issues.append(f"documents table missing column: {col_name}")
                elif actual_columns[col_name] != expected_type:
                    issues.append(
                        f"documents.{col_name} has wrong type: "
                        f"expected {expected_type}, got {actual_columns[col_name]}"
                    )

    except Exception as e:
        issues.append(f"Error validating documents table: {str(e)}")

    return issues


def validate_embeddings_table(conn: Connection) -> list[str]:
    """Validate data_embeddings table structure."""
    issues = []
    required_columns = {
        "id": ["bigint", "bigserial"],
        "text": ["character varying", "varchar", "text"],
        "metadata_": ["json", "jsonb"],
        "node_id": ["character varying", "varchar", "text"],
        "embedding": ["USER-DEFINED"],  # pgvector type
        "document_id": ["uuid"]
    }

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = 'data_embeddings'
                """
            )
            actual_columns = {row[0]: row[1] for row in cursor.fetchall()}

            for col_name, expected_types in required_columns.items():
                if col_name not in actual_columns:
                    issues.append(f"data_embeddings table missing column: {col_name}")
                elif actual_columns[col_name] not in expected_types:
                    issues.append(
                        f"data_embeddings.{col_name} has unexpected type: "
                        f"expected one of {expected_types}, got {actual_columns[col_name]}"
                    )

    except Exception as e:
        issues.append(f"Error validating data_embeddings table: {str(e)}")

    return issues


def validate_indexes(conn: Connection, tables: dict[str, bool]) -> list[str]:
    """Validate required indexes exist."""
    issues = []
    required_indexes = []

    if tables.get("documents"):
        required_indexes.extend([
            "idx_documents_hash",
            "idx_documents_path",
            "idx_documents_status"
        ])

    if tables.get("data_embeddings"):
        required_indexes.append("idx_embeddings_doc")

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                SELECT indexname
                FROM pg_indexes
                WHERE schemaname = 'public'
                """
            )
            existing_indexes = {row[0] for row in cursor.fetchall()}

            for index_name in required_indexes:
                if index_name not in existing_indexes:
                    issues.append(f"Missing index: {index_name}")

    except Exception as e:
        issues.append(f"Error validating indexes: {str(e)}")

    return issues


def check_data_integrity(conn: Connection) -> list[str]:
    """
    Optional data integrity checks (non-blocking).

    Args:
        conn: Active database connection

    Returns:
        List of warning messages
    """
    warnings = []

    try:
        with conn.cursor() as cursor:
            # Check for orphaned embeddings (no document_id)
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM data_embeddings
                WHERE document_id IS NULL
                AND metadata_->>'ref_doc_id' IS NOT NULL
                """
            )
            orphaned_count = cursor.fetchone()[0]
            if orphaned_count > 0:
                warnings.append(
                    f"Found {orphaned_count} orphaned chunks (no document_id set)"
                )

            # Check for documents with zero chunks
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM documents
                WHERE chunk_count = 0
                AND status = 'active'
                """
            )
            zero_chunk_count = cursor.fetchone()[0]
            if zero_chunk_count > 0:
                warnings.append(
                    f"Found {zero_chunk_count} active documents with zero chunks"
                )

            # Check for chunk_count mismatches
            cursor.execute(
                """
                SELECT d.id, d.file_path, d.chunk_count, COUNT(e.id) as actual_count
                FROM documents d
                LEFT JOIN data_embeddings e ON e.document_id = d.id
                WHERE d.status = 'active'
                GROUP BY d.id, d.file_path, d.chunk_count
                HAVING d.chunk_count != COUNT(e.id)
                LIMIT 5
                """
            )
            mismatches = cursor.fetchall()
            if mismatches:
                warnings.append(
                    f"Found {len(mismatches)} documents with chunk_count mismatches "
                    f"(showing first 5)"
                )

    except Exception as e:
        logger.warning(f"Error checking data integrity: {e}")
        warnings.append(f"Data integrity check failed: {str(e)}")

    return warnings
