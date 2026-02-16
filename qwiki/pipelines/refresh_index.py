import logging
from typing import Callable

from llama_index.core import Settings

from qwiki.config import load_config
from qwiki.config.factories import build_progress_tracking_embedding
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
    def run(
        embedding_progress_callback: Callable[[int, int], None] | None = None,
        chunking_callback: Callable[[int], None] | None = None,
    ) -> RefreshResult:
        """Refresh index with changed documents.

        Args:
            embedding_progress_callback: Optional callback(current, total) for embedding progress
            chunking_callback: Optional callback(total_nodes) called after chunking

        Returns:
            RefreshResult with statistics
        """
        cfg = load_config()

        # Health checks: DB connection + table exists + Ollama service + model
        HealthChecker.check_for_refresh()

        if not IndexService.exists():
            raise RefreshIndexPipelineError("Index does not exist. Create it first.")
        index = IndexService.load()
        filesystem_documents = load_documents()
        indexed_hashes = query_vector_store_doc_hash_map()

        # First pass: identify documents that need embedding (new + modified)
        docs_to_embed = []
        result = RefreshResult()

        for doc in filesystem_documents:
            sha_hash = doc.metadata[cfg.hash_field_name]

            if doc.doc_id not in indexed_hashes:
                docs_to_embed.append(doc)
            elif indexed_hashes.get(doc.doc_id) != sha_hash:
                docs_to_embed.append(doc)
            else:
                result.skipped += 1

        # Pre-chunk documents to get total node count for progress tracking
        total_nodes = 0
        if docs_to_embed and (embedding_progress_callback or chunking_callback):
            node_parser = Settings.node_parser
            nodes = node_parser.get_nodes_from_documents(docs_to_embed)
            total_nodes = len(nodes)
            logger.info(f"Will embed {len(docs_to_embed)} documents ({total_nodes} nodes)")

            if chunking_callback:
                chunking_callback(total_nodes)

        # Set up progress tracking if we have documents to embed
        original_embed_model = None
        original_index_embed_model = None
        if docs_to_embed and embedding_progress_callback:
            # Replace both Settings.embed_model and the index's _embed_model
            original_embed_model = Settings.embed_model
            original_index_embed_model = index._embed_model

            progress_model = build_progress_tracking_embedding(
                total_nodes=total_nodes,
                progress_callback=embedding_progress_callback,
            )
            Settings.embed_model = progress_model
            index._embed_model = progress_model

        try:
            # Second pass: actually insert/update documents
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

            # Handle deleted documents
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
        finally:
            # Restore original embed models if we replaced them
            if original_embed_model:
                Settings.embed_model = original_embed_model
            if original_index_embed_model:
                index._embed_model = original_index_embed_model
