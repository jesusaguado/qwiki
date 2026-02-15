import logging
import shutil

from sqlalchemy import create_engine, text

from qwiki.config import config

logger = logging.getLogger(__name__)


def reset_vector_storage() -> None:
    db_url = f"postgresql://{config.DB_USER}:{config.DB_PASSWORD}@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
    engine = create_engine(db_url)
    with engine.connect() as conn:
        query = f"DROP TABLE IF EXISTS data_{config.EMBEDDINGS_TABLE}"
        conn.execute(text(query))
        conn.commit()
    logger.info(f"Deleted table data_{config.EMBEDDINGS_TABLE}")


def reset_index_storage() -> None:
    path = config.INDEX_DIR
    if path.exists():
        shutil.rmtree(path)
        logger.info(f"Deleted index storage at {config.INDEX_DIR}")
    else:
        logger.info("No index storage found to delete")


def reset_all_storage():
    reset_vector_storage()
    reset_index_storage()
