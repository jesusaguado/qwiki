from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.ollama import OllamaEmbedding
from src.config import config


def build_ollama_embedding_model() -> BaseEmbedding:
    ollama_url = f"http://{config.OLLAMA_HOST}:{config.OLLAMA_PORT}"
    model = OllamaEmbedding(model_name=config.EMBEDDING_MODEL, base_url=ollama_url)
    return model
