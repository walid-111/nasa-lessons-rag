"""Step 4: find the best chunks for a question."""

import sys

from fastembed import TextEmbedding

from nasa_rag.index import COLLECTION, DENSE_MODEL, MODEL_CACHE, get_client
from nasa_rag.models import Chunk, SearchResult

TOP_K = 5


class Searcher:
    """Loads the model once, then answers many searches."""

    def __init__(self) -> None:
        self.client = get_client()
        self.dense_model = TextEmbedding(DENSE_MODEL, MODEL_CACHE)

    def search(self, question: str, top_k: int = TOP_K) -> list[SearchResult]:
        """Return the best chunks, best first."""
        dense = next(iter(self.dense_model.query_embed(question))).tolist()
        response = self.client.query_points(
            COLLECTION, query=dense, using="dense", limit=top_k
        )
        return [
            SearchResult(chunk=Chunk(**point.payload), score=point.score)
            for point in response.points
        ]


def main() -> None:
    question = " ".join(sys.argv[1:])
    for result in Searcher().search(question):
        chunk = result.chunk
        print(f"{result.score:6.2f}  {chunk.title} ({chunk.year})  {chunk.url}")


if __name__ == "__main__":
    main()
