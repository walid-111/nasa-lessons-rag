"""Step 2: cut the lessons into small chunks."""

import textwrap
from pathlib import Path

from nasa_rag.models import Chunk, Lesson

MAX_CHARS = 2000


def load_lessons(path: Path) -> list[Lesson]:
    """Read the clean file written by ingest.py."""
    with path.open(encoding="utf-8") as file:
        return [Lesson.model_validate_json(line) for line in file]


def to_paragraphs(lesson: Lesson) -> list[str]:
    """List the paragraphs of a lesson, none longer than MAX_CHARS."""
    sections = {
        "What happened": lesson.driving_event,
        "Lesson learned": lesson.lesson,
        "Recommendation": lesson.recommendation,
    }
    paragraphs = []
    for name, text in sections.items():
        if text:
            for line in f"{name}: {text}".splitlines():
                paragraphs.extend(textwrap.wrap(line, MAX_CHARS))
    return paragraphs


def group(paragraphs: list[str]) -> list[str]:
    """Join paragraphs together until MAX_CHARS is reached."""
    groups = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 1 > MAX_CHARS:
            groups.append(current)
            current = ""
        current = f"{current}\n{paragraph}" if current else paragraph
    if current:
        groups.append(current)
    return groups


def split(lesson: Lesson) -> list[Chunk]:
    """Cut one lesson into chunks. Each chunk starts with the title."""
    return [
        Chunk(
            lesson_id=lesson.id,
            title=lesson.title,
            year=lesson.date.year,
            org=lesson.org,
            url=str(lesson.url),
            text=f"{lesson.title}\n{text}",
        )
        for text in group(to_paragraphs(lesson))
    ]
