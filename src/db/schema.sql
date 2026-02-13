-- Full Database Schema for Wiki Indexing Project
-- PostgreSQL 18 with pgvector extension

-- ============================================================================
-- DOCUMENTS TABLE
-- ============================================================================
-- Tracks document-level metadata for indexed markdown files
-- Primary key (id) uses LlamaIndex's ref_doc_id UUID for direct FK relationship

CREATE TABLE documents (
    id UUID PRIMARY KEY,                      -- LlamaIndex's ref_doc_id
    file_path TEXT UNIQUE NOT NULL,           -- Absolute path to file
    file_name TEXT NOT NULL,                  -- Just the filename
    content_hash TEXT NOT NULL,               -- SHA-256 of file content
    file_size BIGINT NOT NULL,                -- File size in bytes
    last_modified TIMESTAMP NOT NULL,         -- From filesystem mtime
    indexed_at TIMESTAMP NOT NULL,            -- When we indexed it
    last_queried_at TIMESTAMP,                -- When last retrieved in query
    chunk_count INTEGER NOT NULL DEFAULT 0,   -- Number of chunks for this doc
    status TEXT NOT NULL DEFAULT 'active',    -- active, deleted, error
    created_at TIMESTAMP DEFAULT NOW()        -- When record was created
);

-- Indexes for documents table
CREATE INDEX idx_documents_hash ON documents(content_hash);
CREATE INDEX idx_documents_path ON documents(file_path);
CREATE INDEX idx_documents_status ON documents(status);

COMMENT ON TABLE documents IS 'Document-level tracking for indexed markdown files';
COMMENT ON COLUMN documents.id IS 'UUID from LlamaIndex ref_doc_id';
COMMENT ON COLUMN documents.content_hash IS 'SHA-256 hash for change detection';
COMMENT ON COLUMN documents.chunk_count IS 'Number of chunks in data_embeddings';
COMMENT ON COLUMN documents.status IS 'active=indexed, deleted=removed, error=failed';


-- ============================================================================
-- DATA_EMBEDDINGS TABLE (LlamaIndex-managed)
-- ============================================================================
-- Created and managed by LlamaIndex PGVectorStore
-- Contains chunks (nodes) with their embeddings
-- We extend it with document_id FK for tracking

-- Table structure (created by LlamaIndex):
-- CREATE TABLE data_embeddings (
--     id BIGSERIAL PRIMARY KEY,
--     text VARCHAR,                          -- Chunk text content
--     metadata_ JSON,                        -- LlamaIndex metadata (includes ref_doc_id)
--     node_id VARCHAR,                       -- LlamaIndex node UUID
--     embedding VECTOR(768)                  -- nomic-embed-text embeddings
-- );

-- Our addition: link chunks to documents table
ALTER TABLE data_embeddings ADD COLUMN document_id UUID;
ALTER TABLE data_embeddings ADD CONSTRAINT fk_document
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE;
CREATE INDEX idx_embeddings_doc ON data_embeddings(document_id);

-- LlamaIndex-created indexes:
-- CREATE INDEX embeddings_idx_1 ON data_embeddings((metadata_->>'ref_doc_id'));

COMMENT ON COLUMN data_embeddings.document_id IS 'FK to documents table using LlamaIndex ref_doc_id';


-- ============================================================================
-- RELATIONSHIPS
-- ============================================================================
-- documents.id (UUID) = LlamaIndex's ref_doc_id
--   ↓ (one-to-many, CASCADE delete)
-- data_embeddings.document_id (UUID FK)
--
-- When a document is deleted:
--   DELETE FROM documents WHERE id = '...'
--   → Automatically deletes all chunks in data_embeddings via CASCADE
--
-- LlamaIndex metadata connection:
--   data_embeddings.document_id = (metadata_->>'ref_doc_id')::uuid


-- ============================================================================
-- TYPICAL QUERIES
-- ============================================================================

-- Get all documents with chunk counts:
-- SELECT id, file_path, chunk_count, indexed_at, status
-- FROM documents
-- ORDER BY indexed_at DESC;

-- Get all chunks for a specific document:
-- SELECT id, text, node_id
-- FROM data_embeddings
-- WHERE document_id = 'uuid-here';

-- Find documents that need reindexing (hash mismatch):
-- SELECT d.file_path, d.content_hash
-- FROM documents d
-- WHERE d.content_hash != compute_file_hash(d.file_path);  -- pseudocode

-- Delete a document and all its chunks:
-- DELETE FROM documents WHERE file_path = '/path/to/file.md';
-- -- CASCADE automatically deletes all chunks

-- Find orphaned chunks (chunks without a document record):
-- SELECT COUNT(*)
-- FROM data_embeddings
-- WHERE document_id IS NULL
-- AND metadata_->>'ref_doc_id' IS NOT NULL;


-- ============================================================================
-- MIGRATION NOTES
-- ============================================================================
-- Migration 001: Created documents table and added document_id FK
-- - documents table uses UUID PK (LlamaIndex ref_doc_id)
-- - data_embeddings gets document_id UUID FK
-- - Foreign key has ON DELETE CASCADE
-- - Indexes created for performance
