import logging

from sqlalchemy import create_engine, text

from src.config import config
from src.documents.pipeline import DocumentLoadingPipeline
from src.index.recreate import IndexRecreationPipeline

logger = logging.getLogger(__name__)


class IndexRefreshPipeline:
    @staticmethod
    def run() -> None:
        index = IndexRecreationPipeline.run()
        filesystem_documents = DocumentLoadingPipeline.run()

        # Get indexed documents from Postgres vector store
        # When using PGVectorStore, all data is in Postgres, not local docstore
        indexed_hashes = IndexRefreshPipeline._get_indexed_hashes_from_postgres()

        for doc in filesystem_documents:
            sha_hash = doc.metadata[config.HASH_FIELD_NAME]

            if doc.doc_id not in indexed_hashes:
                msg = f"Indexing new document {doc.doc_id}"
                logger.info(msg)
                index.insert(doc)
            elif indexed_hashes.get(doc.doc_id) != sha_hash:
                index.delete_ref_doc(doc.doc_id, delete_from_docstore=True)
                msg = f"Reindexing document {doc.doc_id}: hash changed.\n\tOld hash: {indexed_hashes.get(doc.doc_id)}\n\tNew hash: {sha_hash}"
                logger.info(msg)
                index.insert(doc)
            else:
                msg = f"Skipping {doc.doc_id}: hash unchanged {sha_hash}"
                logger.info(msg)

        indexed_doc_ids = set(indexed_hashes.keys())
        filesystem_doc_ids = set([d.doc_id for d in filesystem_documents])

        indexed_doc_ids_to_delete = indexed_doc_ids - filesystem_doc_ids
        for doc_id in indexed_doc_ids_to_delete:
            msg = f"De-indexing deleted doc {doc_id}"
            logger.info(msg)
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
        index.storage_context.persist(persist_dir=config.INDEX_DIR)
        logger.info(f"Persisted docstore at {config.INDEX_DIR}")

    @staticmethod
    def _get_indexed_hashes_from_postgres() -> dict[str, str]:
        """Query Postgres vector store to get all indexed documents and their hashes."""
        db_url = f"postgresql://{config.DB_USER}:{config.DB_PASSWORD}@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
        engine = create_engine(db_url)

        query = f"""
            SELECT DISTINCT
                metadata_->>'ref_doc_id' as doc_id,
                metadata_->>'{ config.HASH_FIELD_NAME}' as hash
            FROM data_{config.EMBEDDINGS_TABLE}
            WHERE metadata_->>'ref_doc_id' IS NOT NULL
        """

        with engine.connect() as conn:
            result = conn.execute(text(query))
            indexed_hashes = {row[0]: row[1] for row in result if row[0] and row[1]}

        logger.info(f"Found {len(indexed_hashes)} indexed documents in vector store")
        return indexed_hashes
