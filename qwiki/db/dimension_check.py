"""Embedding dimension validation.

Checks if the configured embedding model dimension matches the actual
VECTOR column dimension in the database.
"""

import logging
import re
from typing import Optional

from qwiki.db.connection import get_db_cursor
from qwiki.config import get_model_dimension

logger = logging.getLogger(__name__)


class DimensionMismatchError(Exception):
    """Raised when embedding dimension doesn't match database schema."""
    pass


def get_vector_column_dimension(table_name: str = "data_embeddings", column_name: str = "embedding") -> Optional[int]:
    """Query the actual VECTOR column dimension from PostgreSQL.

    Args:
        table_name: Name of the embeddings table
        column_name: Name of the vector column

    Returns:
        Dimension of the vector column, or None if table/column doesn't exist
    """
    try:
        with get_db_cursor() as (conn, cursor):
            # Check if table exists
            cursor.execute("""
                SELECT EXISTS (
                    SELECT FROM pg_tables
                    WHERE tablename = %s
                );
            """, (table_name,))

            if not cursor.fetchone()[0]:
                logger.debug(f"Table {table_name} does not exist yet")
                return None

            # Get column type definition
            cursor.execute("""
                SELECT data_type, udt_name
                FROM information_schema.columns
                WHERE table_name = %s AND column_name = %s;
            """, (table_name, column_name))

            result = cursor.fetchone()
            if not result:
                logger.debug(f"Column {column_name} not found in {table_name}")
                return None

            data_type, udt_name = result

            # For VECTOR type, we need to query the actual type definition
            # The dimension is part of the type: vector(768)
            cursor.execute("""
                SELECT atttypmod
                FROM pg_attribute
                WHERE attrelid = %s::regclass AND attname = %s;
            """, (table_name, column_name))

            typmod_result = cursor.fetchone()
            if typmod_result and typmod_result[0] > 0:
                # atttypmod for vector(N) is N
                dimension = typmod_result[0]
                logger.debug(f"Vector column {table_name}.{column_name} has dimension {dimension}")
                return dimension

            # Fallback: try to parse from format_type
            cursor.execute("""
                SELECT format_type(atttypid, atttypmod)
                FROM pg_attribute
                WHERE attrelid = %s::regclass AND attname = %s;
            """, (table_name, column_name))

            format_result = cursor.fetchone()
            if format_result:
                type_str = format_result[0]
                # Parse "vector(768)" to extract 768
                match = re.search(r'vector\((\d+)\)', type_str)
                if match:
                    dimension = int(match.group(1))
                    logger.debug(f"Parsed dimension {dimension} from type: {type_str}")
                    return dimension

            logger.warning(f"Could not determine vector dimension for {table_name}.{column_name}")
            return None

    except Exception as e:
        logger.error(f"Failed to query vector dimension: {e}")
        return None


def check_dimension_compatibility(model_name: str) -> tuple[bool, Optional[int], Optional[int]]:
    """Check if the model's dimension matches the database schema.

    Args:
        model_name: Name of the embedding model

    Returns:
        Tuple of (is_compatible, config_dimension, db_dimension)
        - is_compatible: True if dimensions match or DB not initialized
        - config_dimension: Dimension from model registry
        - db_dimension: Dimension from database (None if not initialized)
    """
    # Get dimension from model registry
    try:
        config_dim = get_model_dimension(model_name)
    except ValueError as e:
        logger.error(f"Invalid model name: {e}")
        raise

    # Get dimension from database
    db_dim = get_vector_column_dimension()

    # If database not initialized, always compatible
    if db_dim is None:
        logger.debug("Database not initialized, dimension check skipped")
        return True, config_dim, None

    # Check for mismatch
    is_compatible = (config_dim == db_dim)

    if not is_compatible:
        logger.warning(
            f"Dimension mismatch: config={config_dim} (model={model_name}), db={db_dim}"
        )

    return is_compatible, config_dim, db_dim


def validate_dimension_or_raise(model_name: str) -> None:
    """Validate dimension compatibility and raise if mismatch.

    Args:
        model_name: Name of the embedding model

    Raises:
        DimensionMismatchError: If dimensions don't match
    """
    is_compatible, config_dim, db_dim = check_dimension_compatibility(model_name)

    if not is_compatible:
        raise DimensionMismatchError(
            f"Embedding dimension mismatch!\n"
            f"  Config model: {model_name} ({config_dim} dimensions)\n"
            f"  Database:     VECTOR({db_dim})\n\n"
            f"You must rebuild the database to change embedding models:\n"
            f"  1. qwiki reset --yes\n"
            f"  2. qwiki create\n"
        )
