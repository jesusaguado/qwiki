from llama_index.core import Document, SimpleDirectoryReader
from src.config import config


class DocumentsLoader:
    @classmethod
    def load(cls) -> list[Document]:
        r = SimpleDirectoryReader(
            input_dir=config.DOCS_DIR_PATH,
            required_exts=[config.DOCS_EXTENSION],
            recursive=True,
        )
        return r.load_data()
