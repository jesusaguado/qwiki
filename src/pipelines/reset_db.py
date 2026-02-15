from src.config import config
from sqlalchemy import create_engine, text


class DBResetPipeline:
    @staticmethod
    def run() -> None:
        db_url = f"postgresql://{config.DB_USER}:{config.DB_PASSWORD}@{config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
        engine = create_engine(db_url)
        with engine.connect() as conn:
            query = f"DROP TABLE IF EXISTS data_{config.EMBEDDINGS_TABLE}"
            conn.execute(text(query))
            conn.commit()
