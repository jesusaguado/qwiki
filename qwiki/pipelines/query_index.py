from pathlib import Path

from qwiki.domain.index_query_result import IndexQueryResult
from qwiki.health import HealthChecker
from qwiki.index.service import IndexService

DEFAULT_TOP_K = 3


class QueryIndexPipeline:
    @staticmethod
    def run(query: str, top_k: int = DEFAULT_TOP_K) -> list[IndexQueryResult]:
        # Health checks: DB connection + table exists + has data + Ollama service + model
        HealthChecker.check_for_query()

        index = IndexService.load()
        retriever = index.as_retriever(similarity_top_k=top_k)

        nodes = retriever.retrieve(query)
        seen_filepaths = set()
        query_results: list[IndexQueryResult] = list()
        for n in nodes:
            filepath = n.metadata["file_path"]
            score = n.score or 0.0
            if filepath not in seen_filepaths:
                _result = IndexQueryResult(
                    filepath=Path(filepath),
                    filename=n.metadata["file_name"],
                    score=score,
                )
                query_results.append(_result)
                seen_filepaths.add(filepath)
        return query_results
