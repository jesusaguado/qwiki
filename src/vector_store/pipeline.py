from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.vector_stores.postgres import PGVectorStore

from src.config import config


class VectorStoreBuildingPipeline:
    """Create the vector store connected to vector-capable DB"""

    @staticmethod
    def run() -> BasePydanticVectorStore:
        vs = PGVectorStore.from_params(
            database=config.DB_NAME,
            host=config.DB_HOST,
            port=config.DB_PORT,
            user=config.DB_USER,
            password=config.DB_PASSWORD,
            table_name=config.EMBEDDINGS_TABLE,
            embed_dim=config.EMBEDDINGS_DIM,
        )
        return vs
