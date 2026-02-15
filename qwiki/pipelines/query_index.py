from pathlib import Path

from qwiki.domain.index_query_result import IndexQueryResult
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService
from qwiki.utils.line_position import char_index_to_line_number

DEFAULT_TOP_K = 3


class QueryIndexPipeline:
    @staticmethod
    def run(query: str, top_k: int = DEFAULT_TOP_K) -> list[IndexQueryResult]:
        # Health checks: DB connection + table exists + has data + Ollama service + model
        HealthChecker.check_for_query()

        index = IndexService.load()
        retriever = index.as_retriever(similarity_top_k=top_k)

        nodes = retriever.retrieve(query)

        # Aggregate by document, keeping the highest scoring node for each
        doc_to_best_node = {}
        for n in nodes:
            filepath = n.metadata["file_path"]
            score = n.score or 0.0

            # Keep the node with the highest score for this document
            if filepath not in doc_to_best_node or score > doc_to_best_node[filepath]["score"]:
                doc_to_best_node[filepath] = {
                    "node": n,
                    "score": score,
                }

        # Build results from best nodes
        query_results: list[IndexQueryResult] = []
        for filepath, data in doc_to_best_node.items():
            n = data["node"]
            score = data["score"]

            # Calculate line position from character index
            start_char_idx = n.node.start_char_idx
            if start_char_idx is not None:
                try:
                    line_position = char_index_to_line_number(Path(filepath), start_char_idx)
                except (FileNotFoundError, ValueError):
                    # Fallback to line 1 if we can't calculate position
                    line_position = 1
            else:
                # No character index available, default to line 1
                line_position = 1

            _result = IndexQueryResult(
                filepath=Path(filepath),
                filename=n.metadata["file_name"],
                score=score,
                node_id=n.node.node_id,
                line_position=line_position,
            )
            query_results.append(_result)

        # Sort by score descending (highest first)
        query_results.sort(key=lambda r: r.score, reverse=True)

        return query_results
