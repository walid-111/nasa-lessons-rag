from fastapi.testclient import TestClient

from nasa_rag import api
from nasa_rag.generate import NOT_FOUND


class FakeSearcher:
    """Stands in for the real one, so the test needs no model and no database."""

    def __init__(self) -> None:
        self.client = self

    def search(self, question: str) -> list:
        return []

    def close(self) -> None:
        pass


def test_ask_streams_sources_then_answer(monkeypatch):
    monkeypatch.setattr(api, "Searcher", FakeSearcher)
    with TestClient(api.app) as client:
        response = client.get("/ask", params={"question": "What is this?"})
        assert response.status_code == 200
        assert response.text == (
            "event: sources\ndata: []\n\n"
            f'event: token\ndata: "{NOT_FOUND}"\n\n'
            "event: done\ndata: null\n\n"
        )
        assert client.get("/ask", params={"question": ""}).status_code == 422
