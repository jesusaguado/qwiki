import logging
import shutil

from sqlalchemy import create_engine, text

from qwiki.config import load_config

logger = logging.getLogger(__name__)


def reset_vector_storage() -> None:
    cfg = load_config()
    db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
    engine = create_engine(db_url)
    with engine.connect() as conn:
        query = f"DROP TABLE IF EXISTS data_{cfg.embeddings_table}"
        conn.execute(text(query))
        conn.commit()
    logger.info(f"Deleted table data_{cfg.embeddings_table}")


def reset_index_storage() -> None:
    cfg = load_config()
    path = cfg.index_dir_path
    if path.exists():
        shutil.rmtree(path)
        logger.info(f"Deleted index storage at {path}")
    else:
        logger.info("No index storage found to delete")


def reset_all_storage():
    reset_vector_storage()
    reset_index_storage()
