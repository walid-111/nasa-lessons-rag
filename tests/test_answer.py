import asyncio

from nasa_rag.evaluate import find_rank
from nasa_rag.generate import NOT_FOUND, answer, build_messages
from nasa_rag.models import Chunk, SearchResult
from nasa_rag.search import keep_best_per_lesson


def make_result(lesson_id: int, score: float) -> SearchResult:
    chunk = Chunk(
        lesson_id=lesson_id,
        title="Valve leak",
        year=1999,
        org="Ames Research Center",
        url="https://llis.nasa.gov/lesson/1",
        text=f"Text of lesson {lesson_id}",
    )
    return SearchResult(chunk=chunk, score=score)


def test_one_chunk_per_lesson():
    results = [make_result(1, 9.0), make_result(1, 8.0), make_result(2, 7.0)]
    kept = keep_best_per_lesson(results)
    assert [(r.chunk.lesson_id, r.score) for r in kept] == [(1, 9.0), (2, 7.0)]


def test_prompt_numbers_the_sources():
    messages = build_messages("Why?", [make_result(1, 9.0), make_result(2, 7.0)])
    prompt = messages[1]["content"]
    assert "[1] Text of lesson 1" in prompt
    assert "[2] Text of lesson 2" in prompt
    assert prompt.endswith("Question: Why?")


def test_no_source_means_refusal_without_calling_the_llm():
    async def collect() -> str:
        return "".join([text async for text in answer("Why?", [])])

    assert asyncio.run(collect()) == NOT_FOUND


def test_find_rank():
    assert find_rank([5, 7, 9], [9]) == 3
    assert find_rank([5, 7, 9], [1]) == 0
