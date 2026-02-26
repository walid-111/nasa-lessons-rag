"""Step 1: download the NASA lessons learned and clean them."""

import argparse
import html
import json
import logging
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pydantic import ValidationError

from nasa_rag.models import Lesson

SOURCE_URL = (
    "https://raw.githubusercontent.com/Oht8wooWi8yait9n/llis/main/llis_lessons.jsonl"
)
RAW_PATH = Path("data/raw/llis_lessons.jsonl")
CLEAN_PATH = Path("data/processed/lessons.jsonl")

MISSING = {"", "None", "Not Specified", "Not Applicable"}

logger = logging.getLogger(__name__)


def download(url: str, dest: Path) -> None:
    """Download a file to disk, piece by piece."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=60.0, follow_redirects=True) as response:
        response.raise_for_status()
        with dest.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)


def html_to_text(raw: str | None) -> str:
    """Turn an HTML fragment into clean plain text."""
    if not raw:
        return ""
    soup = BeautifulSoup(raw, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    text = soup.get_text(separator="\n")
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def clean_field(raw: str | None) -> str | None:
    """Decode '&raquo;' into '»', and turn 'None' or 'Not Specified' into None."""
    if raw is None or raw.strip() in MISSING:
        return None
    return html.unescape(raw).strip()


def to_lesson(record: dict) -> Lesson | None:
    """Build a clean Lesson from one raw record, or None if it has no content."""
    driving_event = html_to_text(record.get("driving_event"))
    lesson = html_to_text(record.get("lesson"))
    recommendation = html_to_text(record.get("recommendation"))
    if not (driving_event or lesson or recommendation):
        return None
    title = clean_field(record.get("title")) or f"Lesson {record['id']}"
    return Lesson(
        id=int(record["id"]),
        title=title,
        date=record["date"],
        org=clean_field(record.get("org")) or "Unknown",
        program_phase=clean_field(record.get("program_phase")),
        url=record["live_url"],
        driving_event=driving_event,
        lesson=lesson,
        recommendation=recommendation,
    )


def parse(raw_path: Path) -> list[Lesson]:
    """Read the raw file and return the valid lessons, sorted by id."""
    lessons: dict[int, Lesson] = {}
    skipped = 0
    with raw_path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                lesson = to_lesson(json.loads(line))
            except (json.JSONDecodeError, KeyError, ValidationError) as error:
                logger.warning("Line %d skipped: %s", line_no, error)
                skipped += 1
                continue
            if lesson is None:
                skipped += 1
                continue
            lessons[lesson.id] = lesson
    logger.info("%d lessons kept, %d skipped", len(lessons), skipped)
    return sorted(lessons.values(), key=lambda item: item.id)


def save(lessons: list[Lesson], dest: Path) -> None:
    """Write one lesson per line (JSON Lines)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as file:
        for lesson in lessons:
            file.write(lesson.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and clean NASA lessons.")
    parser.add_argument(
        "--refresh", action="store_true", help="download again even if cached"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.refresh or not RAW_PATH.exists():
        logger.info("Downloading %s", SOURCE_URL)
        download(SOURCE_URL, RAW_PATH)
    lessons = parse(RAW_PATH)
    save(lessons, CLEAN_PATH)
    logger.info("Saved to %s", CLEAN_PATH)


if __name__ == "__main__":
    main()
