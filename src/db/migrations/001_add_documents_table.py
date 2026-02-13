"""
Migration 001: Add documents table and document_id foreign key.

This migration:
1. Creates the documents table with UUID primary key (using LlamaIndex's ref_doc_id)
2. Adds document_id column to data_embeddings with foreign key constraint
3. Populates document_id from existing metadata if data exists
4. Creates indexes for performance

Run: python -m src.db.migrations.001_add_documents_table
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.db.connection import get_db_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def check_table_exists(cursor, table_name: str) -> bool:
    """Check if a table exists in the database."""
    cursor.execute("""
        SELECT EXISTS (
            SELECT FROM information_schema.tables
            WHERE table_schema = 'public'
            AND table_name = %s
        );
    """, (table_name,))
    return cursor.fetchone()[0]


def check_column_exists(cursor, table_name: str, column_name: str) -> bool:
    """Check if a column exists in a table."""
    cursor.execute("""
        SELECT EXISTS (
            SELECT FROM information_schema.columns
            WHERE table_schema = 'public'
            AND table_name = %s
            AND column_name = %s
        );
    """, (table_name, column_name))
    return cursor.fetchone()[0]


def check_index_exists(cursor, index_name: str) -> bool:
    """Check if an index exists."""
    cursor.execute("""
        SELECT EXISTS (
            SELECT FROM pg_indexes
            WHERE schemaname = 'public'
            AND indexname = %s
        );
    """, (index_name,))
    return cursor.fetchone()[0]


def create_documents_table(cursor) -> None:
    """Create the documents table if it doesn't exist."""
    if check_table_exists(cursor, "documents"):
        logger.info("✓ Table 'documents' already exists, skipping")
        return

    logger.info("Creating 'documents' table...")
    cursor.execute("""
        CREATE TABLE documents (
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
    logger.info("✓ Created 'documents' table")


def create_documents_indexes(cursor) -> None:
    """Create indexes on the documents table."""
    indexes = [
        ("idx_documents_hash", "documents", "content_hash"),
        ("idx_documents_path", "documents", "file_path"),
        ("idx_documents_status", "documents", "status"),
    ]

    for index_name, table_name, column_name in indexes:
        if check_index_exists(cursor, index_name):
            logger.info(f"✓ Index '{index_name}' already exists, skipping")
            continue

        logger.info(f"Creating index '{index_name}' on {table_name}({column_name})...")
        cursor.execute(f"""
            CREATE INDEX {index_name} ON {table_name}({column_name});
        """)
        logger.info(f"✓ Created index '{index_name}'")


def add_document_id_column(cursor) -> None:
    """Add document_id column to data_embeddings table."""
    if check_column_exists(cursor, "data_embeddings", "document_id"):
        logger.info("✓ Column 'document_id' already exists in data_embeddings, skipping")
        return

    logger.info("Adding 'document_id' column to data_embeddings...")
    cursor.execute("""
        ALTER TABLE data_embeddings ADD COLUMN document_id UUID;
    """)
    logger.info("✓ Added 'document_id' column")


def add_foreign_key_constraint(cursor) -> None:
    """Add foreign key constraint linking document_id to documents table."""
    # Check if constraint exists
    cursor.execute("""
        SELECT EXISTS (
            SELECT FROM information_schema.table_constraints
            WHERE constraint_schema = 'public'
            AND table_name = 'data_embeddings'
            AND constraint_name = 'fk_document'
            AND constraint_type = 'FOREIGN KEY'
        );
    """)

    if cursor.fetchone()[0]:
        logger.info("✓ Foreign key constraint 'fk_document' already exists, skipping")
        return

    logger.info("Adding foreign key constraint...")
    cursor.execute("""
        ALTER TABLE data_embeddings
        ADD CONSTRAINT fk_document
        FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE;
    """)
    logger.info("✓ Added foreign key constraint with CASCADE delete")


def create_document_id_index(cursor) -> None:
    """Create index on document_id column."""
    index_name = "idx_embeddings_doc"

    if check_index_exists(cursor, index_name):
        logger.info(f"✓ Index '{index_name}' already exists, skipping")
        return

    logger.info(f"Creating index '{index_name}' on data_embeddings(document_id)...")
    cursor.execute(f"""
        CREATE INDEX {index_name} ON data_embeddings(document_id);
    """)
    logger.info(f"✓ Created index '{index_name}'")


def populate_document_id_from_metadata(cursor) -> None:
    """
    Populate document_id from existing ref_doc_id in metadata.

    NOTE: This will only work for chunks that have a corresponding documents record.
    Initially, this will be empty since we haven't populated the documents table yet.
    This is here for future re-runs after documents are populated.
    """
    logger.info("Checking if we can populate document_id from existing metadata...")

    # Check if there are any rows with ref_doc_id but no document_id
    cursor.execute("""
        SELECT COUNT(*)
        FROM data_embeddings
        WHERE document_id IS NULL
        AND metadata_->>'ref_doc_id' IS NOT NULL;
    """)
    count = cursor.fetchone()[0]

    if count == 0:
        logger.info("✓ All rows already have document_id set or no data exists")
        return

    logger.info(f"Found {count} rows with missing document_id, attempting to populate...")

    # Try to populate (will fail if documents don't exist yet, which is expected)
    try:
        cursor.execute("""
            UPDATE data_embeddings
            SET document_id = (metadata_->>'ref_doc_id')::uuid
            WHERE document_id IS NULL
            AND metadata_->>'ref_doc_id' IS NOT NULL
            AND EXISTS (
                SELECT 1 FROM documents
                WHERE documents.id = (data_embeddings.metadata_->>'ref_doc_id')::uuid
            );
        """)
        updated = cursor.rowcount
        logger.info(f"✓ Populated document_id for {updated} rows")

        if updated < count:
            logger.warning(
                f"⚠ Could not populate {count - updated} rows - "
                "corresponding documents don't exist in documents table yet. "
                "This is expected if documents haven't been indexed yet."
            )

    except Exception as e:
        logger.warning(f"⚠ Could not populate document_id: {e}")
        logger.info("This is expected if the documents table is empty")


def run_migration() -> None:
    """Run the full migration."""
    logger.info("=" * 60)
    logger.info("Starting Migration 001: Add documents table")
    logger.info("=" * 60)

    try:
        with get_db_connection() as conn:
            conn.autocommit = False  # Use transaction
            cursor = conn.cursor()

            try:
                # Step 1: Create documents table
                create_documents_table(cursor)

                # Step 2: Create indexes on documents table
                create_documents_indexes(cursor)

                # Step 3: Add document_id column to data_embeddings
                add_document_id_column(cursor)

                # Step 4: Add foreign key constraint
                add_foreign_key_constraint(cursor)

                # Step 5: Create index on document_id
                create_document_id_index(cursor)

                # Step 6: Populate document_id from metadata (best effort)
                populate_document_id_from_metadata(cursor)

                # Commit transaction
                conn.commit()

                logger.info("=" * 60)
                logger.info("✅ Migration 001 completed successfully!")
                logger.info("=" * 60)

            except Exception as e:
                conn.rollback()
                logger.error(f"❌ Migration failed: {e}")
                logger.error("Rolling back changes...")
                raise

    except Exception as e:
        logger.error(f"❌ Failed to connect to database: {e}")
        sys.exit(1)


def verify_migration() -> None:
    """Verify the migration was successful."""
    logger.info("\nVerifying migration...")

    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Check documents table
        if check_table_exists(cursor, "documents"):
            logger.info("✓ documents table exists")

            # Get column count
            cursor.execute("""
                SELECT COUNT(*)
                FROM information_schema.columns
                WHERE table_name = 'documents';
            """)
            col_count = cursor.fetchone()[0]
            logger.info(f"  - Has {col_count} columns")

        # Check data_embeddings modifications
        if check_column_exists(cursor, "data_embeddings", "document_id"):
            logger.info("✓ data_embeddings.document_id column exists")

        # Check indexes
        cursor.execute("""
            SELECT indexname
            FROM pg_indexes
            WHERE tablename IN ('documents', 'data_embeddings')
            AND schemaname = 'public'
            ORDER BY indexname;
        """)
        indexes = cursor.fetchall()
        logger.info(f"✓ Found {len(indexes)} indexes:")
        for idx in indexes:
            logger.info(f"  - {idx[0]}")


if __name__ == "__main__":
    run_migration()
    verify_migration()
