"""Step 1: download the NASA lessons learned."""

from pathlib import Path

import httpx

SOURCE_URL = (
    "https://raw.githubusercontent.com/Oht8wooWi8yait9n/llis/main/llis_lessons.jsonl"
)
RAW_PATH = Path("data/raw/llis_lessons.jsonl")


def download(url: str, dest: Path) -> None:
    """Download a file to disk, piece by piece."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=60.0, follow_redirects=True) as response:
        response.raise_for_status()
        with dest.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)


def main() -> None:
    download(SOURCE_URL, RAW_PATH)
    print(f"Saved to {RAW_PATH}")


if __name__ == "__main__":
    main()
