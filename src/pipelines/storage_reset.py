import logging
import shutil
from src.config import config
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)


class StorageResetPipeline:
    @classmethod
    def run(cls):
        cls.reset_vector_store()
        cls.reset_docstore()

    @staticmethod
    def reset_vector_store() -> None:
        db_url = f"postgresql://{config.DB_USER}:{config.DB_PASSWORD}@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
        engine = create_engine(db_url)
        with engine.connect() as conn:
            query = f"DROP TABLE IF EXISTS data_{config.EMBEDDINGS_TABLE}"
            conn.execute(text(query))
            conn.commit()
        logger.info(f"Deleted table data_{config.EMBEDDINGS_TABLE}")

    @staticmethod
    def reset_docstore() -> None:
        path = config.INDEX_DIR
        if path.exists():
            shutil.rmtree(path)
            logger.info(f"Deleted docstore at {config.INDEX_DIR}")
        else:
            logger.info("No docstore found to delete")
