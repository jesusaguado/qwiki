from llama_index.core import SimpleDirectoryReader, Document

from config import config
from documents.hash import FileHasher


class DocumentLoadingPipeline:
    @classmethod
    def run(cls) -> list[Document]:
        reader = SimpleDirectoryReader(
            input_dir=config.DOCS_DIR_PATH,
            filename_as_id=True,
            recursive=True,
            required_exts=[config.DOCS_EXTENSION],
        )
        docs = reader.load_data()
        for doc in docs:
            sha_hash = FileHasher.hash(doc.metadata["file_path"])
            doc.metadata[config.HASH_FIELD_NAME] = sha_hash
        return docs
