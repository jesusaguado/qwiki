import logging

from qwiki.config import load_config
from qwiki.documents.load import load_documents
from qwiki.domain.refresh_result import RefreshResult
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService
from qwiki.storage.vector_store import query_vector_store_doc_hash_map

logger = logging.getLogger(__name__)


class RefreshIndexPipelineError(Exception):
    pass


class RefreshIndexPipeline:
    @staticmethod
    def run() -> RefreshResult:
        cfg = load_config()

        # Health checks: DB connection + table exists + Ollama service + model
        HealthChecker.check_for_refresh()

        if not IndexService.exists():
            raise RefreshIndexPipelineError("Index does not exist. Create it first.")
        index = IndexService.load()
        filesystem_documents = load_documents()
        indexed_hashes = query_vector_store_doc_hash_map()

        result = RefreshResult()
        for doc in filesystem_documents:
            sha_hash = doc.metadata[cfg.hash_field_name]

            if doc.doc_id not in indexed_hashes:
                msg = f"Indexing new document {doc.doc_id}"
                logger.info(msg)
                index.insert(doc)
                result.new += 1
            elif indexed_hashes.get(doc.doc_id) != sha_hash:
                index.delete_ref_doc(doc.doc_id, delete_from_docstore=True)
                msg = f"Reindexing document {doc.doc_id}: hash changed.\n\tOld hash: {indexed_hashes.get(doc.doc_id)}\n\tNew hash: {sha_hash}"
                logger.info(msg)
                index.insert(doc)
                result.refreshed += 1
            else:
                msg = f"Skipping {doc.doc_id}: hash unchanged {sha_hash}"
                logger.info(msg)
                result.skipped += 1

        indexed_doc_ids = set(indexed_hashes.keys())
        filesystem_doc_ids = set([d.doc_id for d in filesystem_documents])

        indexed_doc_ids_to_delete = indexed_doc_ids - filesystem_doc_ids
        for doc_id in indexed_doc_ids_to_delete:
            msg = f"De-indexing deleted doc {doc_id}"
            logger.info(msg)
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
            result.deleted += 1
        index.storage_context.persist(persist_dir=cfg.index_dir_path)
        logger.info(f"Persisted index at {cfg.index_dir_path}")
        return result
