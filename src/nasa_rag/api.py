"""Step 6: the web API and the web page."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from nasa_rag.generate import answer
from nasa_rag.search import Searcher

INDEX_HTML = Path(__file__).parent / "static" / "index.html"

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the models once, when the server starts."""
    app.state.searcher = Searcher()
    yield
    app.state.searcher.client.close()


app = FastAPI(title="NASA Lessons RAG", lifespan=lifespan)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ask")
async def ask(
    request: Request,
    question: Annotated[str, Query(min_length=3, max_length=500)],
) -> StreamingResponse:
    """Send the sources first, then the answer word by word."""
    searcher = request.app.state.searcher
    return StreamingResponse(events(searcher, question), media_type="text/event-stream")


async def events(searcher: Searcher, question: str) -> AsyncIterator[str]:
    """Produce the events: one 'sources', many 'token', one 'done'."""
    results = await run_in_threadpool(searcher.search, question)
    yield sse("sources", [result.model_dump() for result in results])
    try:
        async for text in answer(question, results):
            yield sse("token", text)
    except httpx.HTTPError:
        logger.exception("LLM call failed")
        yield sse("failed", "The language model is not available.")
    yield sse("done", None)


def sse(event: str, data: object) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
