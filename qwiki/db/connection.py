"""Database connection utilities for PostgreSQL."""

import logging
from contextlib import contextmanager
from typing import Any, Generator

import psycopg2
from psycopg2 import pool
from psycopg2.extensions import connection as Connection
from psycopg2.extras import DictCursor

from src.config import config

logger = logging.getLogger(__name__)

# Connection pool - lazy initialized
_connection_pool: pool.SimpleConnectionPool | None = None


def get_connection_pool() -> pool.SimpleConnectionPool:
    """Get or create the connection pool."""
    global _connection_pool

    if _connection_pool is None:
        logger.info("Initializing database connection pool")
        _connection_pool = pool.SimpleConnectionPool(
            minconn=1,
            maxconn=10,
            dbname=config.DB_NAME,
            user=config.DB_USER,
            password=config.DB_PASSWORD,
            host=config.DB_HOST,
            port=config.DB_PORT,
        )

    return _connection_pool


def get_connection() -> Connection:
    """Get a connection from the pool."""
    pool = get_connection_pool()
    conn = pool.getconn()
    logger.debug("Retrieved connection from pool")
    return conn


def return_connection(conn: Connection) -> None:
    """Return a connection to the pool."""
    pool = get_connection_pool()
    pool.putconn(conn)
    logger.debug("Returned connection to pool")


@contextmanager
def get_db_connection() -> Generator[Connection, None, None]:
    """
    Context manager for database connections.

    Usage:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM table")
    """
    conn = get_connection()
    try:
        yield conn
    finally:
        return_connection(conn)


@contextmanager
def get_db_cursor(dict_cursor: bool = False) -> Generator[Any, None, None]:
    """
    Context manager for database cursors with automatic connection handling.

    Args:
        dict_cursor: If True, use DictCursor for dict-like row access

    Usage:
        with get_db_cursor() as cursor:
            cursor.execute("SELECT * FROM table")
            rows = cursor.fetchall()
    """
    conn = get_connection()
    cursor_factory = DictCursor if dict_cursor else None

    try:
        cursor = conn.cursor(cursor_factory=cursor_factory)
        yield cursor
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        return_connection(conn)


def execute_sql(sql: str, params: tuple | None = None, fetch: bool = False) -> list[Any] | None:
    """
    Execute a SQL statement with automatic connection handling.

    Args:
        sql: SQL statement to execute
        params: Optional parameters for parameterized queries
        fetch: If True, return results from fetchall()

    Returns:
        Query results if fetch=True, otherwise None
    """
    with get_db_cursor() as cursor:
        cursor.execute(sql, params)
        if fetch:
            return cursor.fetchall()
        return None


def close_all_connections() -> None:
    """Close all connections in the pool. Call on application shutdown."""
    global _connection_pool
    if _connection_pool is not None:
        _connection_pool.closeall()
        _connection_pool = None
        logger.info("Closed all database connections")
