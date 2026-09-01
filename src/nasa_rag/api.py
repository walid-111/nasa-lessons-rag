"""Step 6: the web API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query, Request

from nasa_rag.generate import answer
from nasa_rag.search import Searcher


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models once, when the server starts."""
    app.state.searcher = Searcher()
    yield
    app.state.searcher.client.close()


app = FastAPI(title="NASA Lessons RAG", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ask")
async def ask(
    request: Request,
    question: Annotated[str, Query(min_length=3, max_length=500)],
) -> dict:
    """Search the lessons, then answer the question."""
    results = request.app.state.searcher.search(question)
    text = "".join([part async for part in answer(question, results)])
    return {"answer": text, "sources": [result.model_dump() for result in results]}
