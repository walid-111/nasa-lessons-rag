"""Step 7: measure the quality of the search and of the refusal."""

import time
from pathlib import Path
from statistics import mean, median
from typing import get_args

from pydantic import BaseModel

from nasa_rag.config import settings
from nasa_rag.search import Mode, Searcher

QUESTIONS_PATH = Path("eval/questions.jsonl")


class Question(BaseModel):
    """A test question. No lesson_ids means that NASA has no answer to it."""

    question: str
    lesson_ids: list[int]


def find_rank(found: list[int], expected: list[int]) -> int:
    """Position of the first right lesson (1 = first), or 0 if it is missing."""
    for rank, lesson_id in enumerate(found, start=1):
        if lesson_id in expected:
            return rank
    return 0


def evaluate_search(searcher: Searcher, questions: list[Question]) -> list[str]:
    """Compare the four search modes on the questions that have an answer."""
    lines = [
        "| Search | Hit@1 | Hit@5 | MRR@10 | Median time |",
        "|---|---|---|---|---|",
    ]
    for mode in get_args(Mode):
        ranks, times = [], []
        for item in questions:
            start = time.perf_counter()
            results = searcher.search(item.question, mode, top_k=10)
            times.append(time.perf_counter() - start)
            found = [result.chunk.lesson_id for result in results]
            ranks.append(find_rank(found, item.lesson_ids))
        hit_1 = mean(rank == 1 for rank in ranks)
        hit_5 = mean(1 <= rank <= 5 for rank in ranks)
        mrr = mean(1 / rank if rank else 0 for rank in ranks)
        lines.append(
            f"| {mode} | {hit_1:.1%} | {hit_5:.1%} | {mrr:.3f} "
            f"| {median(times) * 1000:.0f} ms |"
        )
    return lines


def evaluate_threshold(
    searcher: Searcher, answerable: list[Question], unanswerable: list[Question]
) -> list[str]:
    """Check that min_score lets good questions in and keeps the others out."""

    def accepted(item: Question) -> bool:
        return len(searcher.search(item.question)) > 0

    kept = sum(accepted(item) for item in answerable)
    refused = sum(not accepted(item) for item in unanswerable)
    return [
        f"- Questions with an answer that pass: {kept} / {len(answerable)}",
        f"- Questions without an answer that are refused: "
        f"{refused} / {len(unanswerable)}",
    ]


def main() -> None:
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        questions = [Question.model_validate_json(line) for line in file]
    answerable = [item for item in questions if item.lesson_ids]
    unanswerable = [item for item in questions if not item.lesson_ids]

    searcher = Searcher()
    report = [f"## Search ({len(answerable)} questions)", ""]
    report += evaluate_search(searcher, answerable)
    report += ["", f"## Refusal (min_score = {settings.min_score})", ""]
    report += evaluate_threshold(searcher, answerable, unanswerable)
    print("\n".join(report))


if __name__ == "__main__":
    main()
