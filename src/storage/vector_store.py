from llama_index.vector_stores.postgres import PGVectorStore

from src.config import config


def create_vector_store() -> PGVectorStore:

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
