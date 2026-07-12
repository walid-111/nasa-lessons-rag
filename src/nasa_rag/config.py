"""All the settings of the project, in one place."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Default values. Each one can be changed with an environment variable."""

    # Vector database, stored in a local folder.
    qdrant_path: str = "data/qdrant"
    collection: str = "nasa_lessons"

    # Search models. They run on the CPU and are downloaded once.
    model_cache: str = "data/models"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Search.
    candidates: int = 20
    top_k: int = 5


settings = Settings()
