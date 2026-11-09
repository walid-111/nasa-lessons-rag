"""Step 7: measure the quality of the search and of the answers."""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from statistics import mean, median
from typing import get_args

from pydantic import BaseModel

from nasa_rag.config import settings
from nasa_rag.generate import NOT_FOUND, answer
from nasa_rag.search import Mode, Searcher

QUESTIONS_PATH = Path("eval/questions.jsonl")
RESULTS_PATH = Path("eval/results.md")
ANSWERS_PATH = Path("eval/answers.jsonl")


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


async def evaluate_answers(searcher: Searcher, questions: list[Question]) -> list[str]:
    """Ask the LLM every question and check the citations of its answers."""
    right_source, wrong_number, refused, times = 0, 0, 0, []
    with ANSWERS_PATH.open("w", encoding="utf-8") as file:
        for item in questions:
            start = time.perf_counter()
            results = searcher.search(item.question)
            text = "".join([part async for part in answer(item.question, results)])
            times.append(time.perf_counter() - start)

            numbers = {int(number) for number in re.findall(r"\[(\d+)\]", text)}
            valid = {number for number in numbers if 1 <= number <= len(results)}
            cited = [results[number - 1].chunk.lesson_id for number in sorted(valid)]
            right_source += find_rank(cited, item.lesson_ids) > 0
            wrong_number += numbers != valid
            refused += NOT_FOUND in text
            record = {"question": item.question, "answer": text, "cited": cited}
            file.write(json.dumps(record) + "\n")
    total = len(questions)
    return [
        f"- Model: {settings.llm_model}",
        f"- Answers that cite the right lesson: {right_source} / {total}",
        f"- Answers that cite a source that does not exist: {wrong_number} / {total}",
        f"- Wrong refusals: {refused} / {total}",
        f"- Median time for a full answer: {median(times):.1f} s",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG.")
    parser.add_argument("--answers", action="store_true", help="also test the LLM")
    args = parser.parse_args()

    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        questions = [Question.model_validate_json(line) for line in file]
    answerable = [item for item in questions if item.lesson_ids]
    unanswerable = [item for item in questions if not item.lesson_ids]

    searcher = Searcher()
    report = ["# Results", "", f"## Search ({len(answerable)} questions)", ""]
    report += evaluate_search(searcher, answerable)
    report += ["", f"## Refusal (min_score = {settings.min_score})", ""]
    report += evaluate_threshold(searcher, answerable, unanswerable)
    if args.answers:
        report += ["", "## Answers", ""]
        report += asyncio.run(evaluate_answers(searcher, answerable))

    text = "\n".join(report) + "\n"
    RESULTS_PATH.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
