"""Data models shared by the whole project."""

from datetime import date

from pydantic import BaseModel, HttpUrl


class Lesson(BaseModel):
    """One cleaned NASA lesson learned."""

    id: int
    title: str
    date: date
    org: str
    program_phase: str | None
    url: HttpUrl
    driving_event: str
    lesson: str
    recommendation: str


class Chunk(BaseModel):
    """A piece of a lesson, small enough to be searched and read by the LLM."""

    lesson_id: int
    title: str
    year: int
    org: str
    url: str
    text: str


class SearchResult(BaseModel):
    """A chunk found by the search, with its score."""

    chunk: Chunk
    score: float
