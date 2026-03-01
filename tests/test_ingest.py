from nasa_rag.ingest import clean_field, html_to_text, to_lesson

RECORD = {
    "id": "42",
    "title": "None",
    "date": "1999-01-31",
    "org": "Ames Research Center",
    "program_phase": "Implementation &raquo; Phase B",
    "live_url": "https://llis.nasa.gov/lesson/42",
    "driving_event": "<p>A valve&nbsp;leaked.</p><p>Twice.<br/>Badly.</p>",
    "lesson": "Check the valves.",
    "recommendation": None,
}


def test_html_becomes_plain_text():
    assert html_to_text(RECORD["driving_event"]) == "A valve leaked.\nTwice.\nBadly."


def test_missing_values_become_none():
    assert clean_field("Not Specified") is None
    assert clean_field("Phase A &amp; B") == "Phase A & B"


def test_record_becomes_a_clean_lesson():
    lesson = to_lesson(RECORD)
    assert lesson.id == 42
    assert lesson.title == "Lesson 42"
    assert lesson.program_phase == "Implementation » Phase B"
    assert lesson.recommendation == ""


def test_empty_record_is_skipped():
    empty = RECORD | {"driving_event": "", "lesson": None, "recommendation": ""}
    assert to_lesson(empty) is None
