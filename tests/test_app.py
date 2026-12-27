from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.answer import NO_ANSWER, answer
from app.ingest import chunk_folder
from app.main import app
from app.search import DOCS, LocalSearch, index_definition

client = TestClient(app)
search = LocalSearch(chunk_folder(DOCS))


def test_cited_answer():
    reply = client.post("/ask", json={"question": "How do I clear a belt jam?"}).json()
    assert "lockout" in reply["answer"] and reply["citations"][0]["section"] == "Belt jam"


def test_unknown_question_is_refused():
    reply = client.post("/ask", json={"question": "What is the canteen menu today?"}).json()
    assert reply == {"answer": NO_ANSWER, "citations": []}


def test_api_key(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "k")
    body = {"question": "How do I clear a belt jam?"}
    assert client.post("/ask", json=body).status_code == 401
    assert client.post("/ask", json=body, headers={"X-API-Key": "k"}).status_code == 200


def test_model_answer_needs_a_citation():
    question = "How do I clear a belt jam?"
    good = answer(question, search, FakeListChatModel(responses=["Stop the belt first [1]"]))
    bad = answer(question, search, FakeListChatModel(responses=["Just pull it out"]))
    assert good["citations"] and bad["answer"] == NO_ANSWER


def test_index_has_vector_field():
    assert [f.name for f in index_definition("x").fields][-1] == "vector"
