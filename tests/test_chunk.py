from nasa_rag.chunk import MAX_CHARS, group, split
from nasa_rag.models import Lesson


def make_lesson(driving_event: str) -> Lesson:
    return Lesson(
        id=1,
        title="Valve leak",
        date="1999-01-31",
        org="Ames Research Center",
        program_phase=None,
        url="https://llis.nasa.gov/lesson/1",
        driving_event=driving_event,
        lesson="Check the valves.",
        recommendation="",
    )


def test_short_lesson_stays_in_one_chunk():
    chunks = split(make_lesson("A valve leaked."))
    assert len(chunks) == 1
    assert chunks[0].text == (
        "Valve leak\nWhat happened: A valve leaked.\nLesson learned: Check the valves."
    )


def test_long_lesson_is_cut_without_losing_words():
    chunks = split(make_lesson("word " * 1000))
    assert len(chunks) > 1
    assert all(chunk.text.startswith("Valve leak\n") for chunk in chunks)
    assert sum(chunk.text.count("word") for chunk in chunks) == 1000


def test_groups_respect_the_limit():
    groups = group(["a" * 900, "b" * 900, "c" * 100])
    assert [len(text) for text in groups] == [900, 1001]
    assert all(len(text) <= MAX_CHARS for text in groups)
