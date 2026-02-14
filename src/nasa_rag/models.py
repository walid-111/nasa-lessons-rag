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
