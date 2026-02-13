from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.indices.base import BaseIndex
from llama_index.core.schema import Document

from pathlib import Path

from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.embeddings.ollama.base import BaseEmbedding

from src.config import config
from src.utils.llm import build_ollama_embedding_model
from src.utils.vector_store import build_pg_vector_store
from src.domain.index_query_result import IndexQueryResult


def load_local_docs() -> list[Document]:
    reader = SimpleDirectoryReader(input_dir=config.DOCS_DIR_PATH)
    docs = reader.load_data()
    return docs


def load_existing_index(
    vector_store: BasePydanticVectorStore, embed_model: BaseEmbedding
) -> BaseIndex:
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store, embed_model=embed_model)
    return index


def initialize_index(
    docs: list[Document], storage_context: StorageContext, embed_model: BaseEmbedding
) -> BaseIndex:
    index = VectorStoreIndex.from_documents(
        documents=docs,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    return index


def build_retriever() -> BaseRetriever:
    vs = build_pg_vector_store()
    docs = load_local_docs()
    sc = StorageContext.from_defaults(vector_store=vs)
    embed_model = build_ollama_embedding_model()
    # index = initialize_index(docs=docs, storage_context=sc, embed_model=embed_model)
    index = load_existing_index(vector_store=vs, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=5)
    return retriever


def query_pipeline(query: str) -> list[IndexQueryResult]:
    retriever = build_retriever()
    nodes = retriever.retrieve(query)

    seen_filepaths = set()
    rank: list[IndexQueryResult] = list()
    for n in nodes:
        filepath = n.metadata["file_path"]
        score = n.score or 0.0
        if filepath not in seen_filepaths:
            _result = IndexQueryResult(
                filepath=Path(filepath), filename=n.metadata["file_name"], score=score
            )
            rank.append(_result)
            seen_filepaths.add(filepath)
    return rank


def main() -> None:
    query = "ducks"
    results = query_pipeline(query)
    for r in results:
        print(r.filename, r.score)


if __name__ == "__main__":
    main()
