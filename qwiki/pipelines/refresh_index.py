import logging

from qwiki.config import config
from qwiki.documents.load import load_documents
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService
from qwiki.storage.vector_store import query_vector_store_doc_hash_map

logger = logging.getLogger(__name__)


class RefreshIndexPipelineError(Exception):
    pass


class RefreshIndexPipeline:
    @staticmethod
    def run() -> None:
        # Health checks: DB connection + table exists + Ollama service + model
        HealthChecker.check_for_refresh()

        if not IndexService.exists():
            raise RefreshIndexPipelineError("Index does not exist. Create it first.")
        index = IndexService.load()
        filesystem_documents = load_documents()
        indexed_hashes = query_vector_store_doc_hash_map()

        counters = {
            "changed": 0,
            "deleted": 0,
            "new": 0,
            "skipped": 0
        }
        for doc in filesystem_documents:
            sha_hash = doc.metadata[config.HASH_FIELD_NAME]

            if doc.doc_id not in indexed_hashes:
                msg = f"Indexing new document {doc.doc_id}"
                logger.info(msg)
                index.insert(doc)
                counters["new"] += 1
            elif indexed_hashes.get(doc.doc_id) != sha_hash:
                index.delete_ref_doc(doc.doc_id, delete_from_docstore=True)
                msg = f"Reindexing document {doc.doc_id}: hash changed.\n\tOld hash: {indexed_hashes.get(doc.doc_id)}\n\tNew hash: {sha_hash}"
                logger.info(msg)
                index.insert(doc)
                counters["changed"] += 1
            else:
                msg = f"Skipping {doc.doc_id}: hash unchanged {sha_hash}"
                logger.info(msg)
                counters["skipped"] += 1

        indexed_doc_ids = set(indexed_hashes.keys())
        filesystem_doc_ids = set([d.doc_id for d in filesystem_documents])

        indexed_doc_ids_to_delete = indexed_doc_ids - filesystem_doc_ids
        for doc_id in indexed_doc_ids_to_delete:
            msg = f"De-indexing deleted doc {doc_id}"
            logger.info(msg)
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
            counters["deleted"] += 1
        index.storage_context.persist(persist_dir=config.INDEX_DIR)
        logger.info(f"Persisted index at {config.INDEX_DIR}")
        logger.info(f"\t New documents:         {counters['new']}")
        logger.info(f"\t Re-indexed documents:  {counters['changed']}")
        logger.info(f"\t Deleted documents:     {counters['deleted']}")
        logger.info(f"\t Skipped documents:     {counters['skipped']}")
