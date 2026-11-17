"""Step 3: turn the chunks into vectors and store them in Qdrant."""

import logging

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from nasa_rag.chunk import load_lessons, split
from nasa_rag.config import settings
from nasa_rag.ingest import CLEAN_PATH

BATCH_SIZE = 64

logger = logging.getLogger(__name__)


def get_client() -> QdrantClient:
    """Connect to the Qdrant server, or open the local folder."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    return QdrantClient(path=settings.qdrant_path, force_disable_check_same_thread=True)


def create_collection(client: QdrantClient, dense_size: int) -> None:
    """Start from an empty collection with two vectors per chunk."""
    if client.collection_exists(settings.collection):
        client.delete_collection(settings.collection)
    client.create_collection(
        settings.collection,
        vectors_config={
            "dense": models.VectorParams(
                size=dense_size, distance=models.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    lessons = load_lessons(CLEAN_PATH)
    chunks = [chunk for lesson in lessons for chunk in split(lesson)]
    logger.info("%d lessons cut into %d chunks", len(lessons), len(chunks))

    dense_model = TextEmbedding(settings.dense_model, settings.model_cache)
    sparse_model = SparseTextEmbedding(settings.sparse_model, settings.model_cache)
    client = get_client()
    create_collection(client, dense_model.embedding_size)

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk.text for chunk in batch]
        dense_vectors = dense_model.embed(texts)
        sparse_vectors = sparse_model.embed(texts)
        points = [
            models.PointStruct(
                id=start + position,
                vector={
                    "dense": dense.tolist(),
                    "bm25": models.SparseVector(**sparse.as_object()),
                },
                payload=chunk.model_dump(),
            )
            for position, (chunk, dense, sparse) in enumerate(
                zip(batch, dense_vectors, sparse_vectors, strict=True)
            )
        ]
        client.upsert(settings.collection, points)
        logger.info("%d / %d chunks indexed", start + len(batch), len(chunks))

    client.close()


if __name__ == "__main__":
    main()
