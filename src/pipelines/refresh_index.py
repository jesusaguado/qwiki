import logging

from src.config import config
from src.documents.pipeline import DocumentLoadingPipeline
from src.index.recreate import IndexRecreationPipeline

logger = logging.getLogger(__name__)


class IndexRefreshPipeline:
    @staticmethod
    def run() -> None:
        index = IndexRecreationPipeline.run()
        filesystem_documents = DocumentLoadingPipeline.run()

        docstore = index.storage_context.docstore
        indexed_hashes = {
            doc.doc_id: doc.metadata[config.HASH_FIELD_NAME]
            for doc in docstore.docs.values()
        }

        for doc in filesystem_documents:
            sha_hash = doc.metadata[config.HASH_FIELD_NAME]

            if indexed_hashes.get(doc.doc_id) != sha_hash:
                index.delete_ref_doc(doc.doc_id, delete_from_docstore=True)
                new_version_of_doc = ...
                index.insert(new_version_of_doc)
                msg = f"Reindexing document {doc.doc_id}: hash changed"
                logger.info(msg)
            else:
                msg = f"Skipping {doc.doc_id}: hash unchanged"
                logger.info(msg)

        indexed_doc_ids = set(indexed_hashes.keys())
        filesystem_doc_ids = set([d.doc_id for d in filesystem_documents])

        indexed_doc_ids_to_delete = indexed_doc_ids - filesystem_doc_ids
        for doc_id in indexed_doc_ids_to_delete:
            msg = "fDe-indexing deleted doc {doc_id}"
            logger.info(msg)
            index.delete_ref_doc(doc_id, delete_from_docstore=True)
