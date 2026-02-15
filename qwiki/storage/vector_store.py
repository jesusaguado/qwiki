from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import create_engine, text

from qwiki.config import config
from qwiki.domain.exceptions import DBReadError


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


def query_vector_store_doc_hash_map() -> dict[str, str]:
    db_url = f"postgresql://{config.DB_USER}:{config.DB_PASSWORD}@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
    engine = create_engine(db_url)

    query = f"""
        SELECT DISTINCT
            metadata_->>'ref_doc_id' as doc_id,
            metadata_->>'{config.HASH_FIELD_NAME}' as hash
        FROM data_{config.EMBEDDINGS_TABLE}
        WHERE metadata_->>'ref_doc_id' IS NOT NULL
    """

    try:
        with engine.connect() as conn:
            result = conn.execute(text(query))
            indexed_hashes = {row[0]: row[1] for row in result if row[0] and row[1]}
        return indexed_hashes
    except Exception as e:
        raise DBReadError(e)
