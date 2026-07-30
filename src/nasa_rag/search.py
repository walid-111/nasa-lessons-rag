"""Step 4: find the best chunks for a question."""

import sys
from typing import Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models

from nasa_rag.config import settings
from nasa_rag.index import get_client
from nasa_rag.models import Chunk, SearchResult

Mode = Literal["dense", "bm25", "hybrid", "rerank"]


class Searcher:
    """Loads the models once, then answers many searches."""

    def __init__(self) -> None:
        self.client = get_client()
        self.dense_model = TextEmbedding(settings.dense_model, settings.model_cache)
        self.sparse_model = SparseTextEmbedding(
            settings.sparse_model, settings.model_cache
        )
        self.reranker = TextCrossEncoder(settings.rerank_model, settings.model_cache)

    def search(
        self, question: str, mode: Mode = "rerank", top_k: int = settings.top_k
    ) -> list[SearchResult]:
        """Return the best chunks, best first, with one chunk per lesson."""
        results = self._query_qdrant(question, mode)
        if mode == "rerank":
            results = self._rerank(question, results)
        return keep_best_per_lesson(results)[:top_k]

    def _query_qdrant(self, question: str, mode: Mode) -> list[SearchResult]:
        """Ask Qdrant for the candidates, by meaning, by keywords or both."""
        dense = next(iter(self.dense_model.query_embed(question))).tolist()
        sparse = next(iter(self.sparse_model.query_embed(question)))
        bm25 = models.SparseVector(**sparse.as_object())
        limit = settings.candidates

        if mode == "dense":
            query = {"query": dense, "using": "dense"}
        elif mode == "bm25":
            query = {"query": bm25, "using": "bm25"}
        else:
            query = {
                "prefetch": [
                    models.Prefetch(query=dense, using="dense", limit=limit),
                    models.Prefetch(query=bm25, using="bm25", limit=limit),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        response = self.client.query_points(settings.collection, limit=limit, **query)
        return [
            SearchResult(chunk=Chunk(**point.payload), score=point.score)
            for point in response.points
        ]

    def _rerank(self, question: str, results: list[SearchResult]) -> list[SearchResult]:
        """Score each chunk with a more precise model and drop the weak ones."""
        texts = [result.chunk.text for result in results]
        scores = self.reranker.rerank(question, texts)
        rescored = [
            SearchResult(chunk=result.chunk, score=score)
            for result, score in zip(results, scores, strict=True)
            if score >= settings.min_score
        ]
        return sorted(rescored, key=lambda result: result.score, reverse=True)


def keep_best_per_lesson(results: list[SearchResult]) -> list[SearchResult]:
    """Keep only the first (best) chunk of each lesson."""
    best: dict[int, SearchResult] = {}
    for result in results:
        best.setdefault(result.chunk.lesson_id, result)
    return list(best.values())


def main() -> None:
    question = " ".join(sys.argv[1:])
    for result in Searcher().search(question):
        chunk = result.chunk
        print(f"{result.score:6.2f}  {chunk.title} ({chunk.year})  {chunk.url}")


if __name__ == "__main__":
    main()
