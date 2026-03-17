"""Step 3: turn the chunks into vectors and store them in Qdrant."""

import logging

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from nasa_rag.chunk import load_lessons, split
from nasa_rag.ingest import CLEAN_PATH

QDRANT_PATH = "data/qdrant"
COLLECTION = "nasa_lessons"
MODEL_CACHE = "data/models"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 64

logger = logging.getLogger(__name__)


def get_client() -> QdrantClient:
    """Open the database, stored in a local folder."""
    return QdrantClient(path=QDRANT_PATH)


def create_collection(client: QdrantClient, dense_size: int) -> None:
    """Start from an empty collection."""
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_size, distance=models.Distance.COSINE
            )
        },
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    lessons = load_lessons(CLEAN_PATH)
    chunks = [chunk for lesson in lessons for chunk in split(lesson)]
    logger.info("%d lessons cut into %d chunks", len(lessons), len(chunks))

    dense_model = TextEmbedding(DENSE_MODEL, MODEL_CACHE)
    client = get_client()
    create_collection(client, dense_model.embedding_size)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectors = dense_model.embed([chunk.text for chunk in batch])
        points = [
            models.PointStruct(
                id=start + position,
                vector={"dense": vector.tolist()},
                payload=chunk.model_dump(),
            )
            for position, (chunk, vector) in enumerate(zip(batch, vectors, strict=True))
        ]
        client.upsert(COLLECTION, points)
        logger.info("%d / %d chunks indexed", start + len(batch), len(chunks))

    client.close()


if __name__ == "__main__":
    main()
