"""All the settings of the project, in one place."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Default values. Each one can be changed with an environment variable."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Vector database. Empty url = database stored in a local folder, no server.
    qdrant_url: str = ""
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
    min_score: float = -2.5  # reranker score under which a chunk is ignored

    # LLM. Any server that speaks the OpenAI API works.
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2:3b"
    llm_api_key: str = "ollama"
    llm_max_tokens: int = 300


settings = Settings()
