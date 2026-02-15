from llama_index.vector_stores.postgres import PGVectorStore
from sqlalchemy import create_engine, text

from qwiki.config import load_config
from qwiki.domain.exceptions import DBReadError


def create_vector_store() -> PGVectorStore:
    cfg = load_config()

    vs = PGVectorStore.from_params(
        database=cfg.db_name,
        host=cfg.db_host,
        port=str(cfg.db_port),
        user=cfg.db_user,
        password=cfg.db_password,
        table_name=cfg.embeddings_table,
        embed_dim=cfg.embedding_dimension,
    )
    return vs


def query_vector_store_doc_hash_map() -> dict[str, str]:
    cfg = load_config()
    db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
    engine = create_engine(db_url)

    query = f"""
        SELECT DISTINCT
            metadata_->>'ref_doc_id' as doc_id,
            metadata_->>'{cfg.hash_field_name}' as hash
        FROM data_{cfg.embeddings_table}
        WHERE metadata_->>'ref_doc_id' IS NOT NULL
    """

    try:
        with engine.connect() as conn:
            result = conn.execute(text(query))
            indexed_hashes = {row[0]: row[1] for row in result if row[0] and row[1]}
        return indexed_hashes
    except Exception as e:
        raise DBReadError(e)
