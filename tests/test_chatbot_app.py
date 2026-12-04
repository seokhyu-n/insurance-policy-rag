"""chatbot.app: FastAPI 엔드포인트. run_turn과 코퍼스는 가짜로 넣는다(모델·API 안 부름)."""

import sys

import pytest
from fastapi.testclient import TestClient

from chatbot import app as appmod

CFG = {"models": {"fast": "h", "answer": "s"}, "max_tool_calls": 3, "recent_turns": 3}


def _result(status="answered"):
    return {"question": "q", "status": status, "answer_markdown": "답 [1]", "standalone_question": "독립 q",
            "intent": {"intent": "보장여부", "rider": None}, "judge": {"score": 2, "reason": "", "missing": []},
            "conditions": [], "citations": [{"chunk_id": "c1", "page": 3, "clause": "제3조", "quote": "x"}],
            "dropped_citations": [], "follow_up_question": "", "customer_script": "안내",
            "hits": [{"chunk_id": "c1", "page": 3, "page_end": 3, "clause": "제3조", "rider": None, "text": "원문"}],
            "escalated": False, "tool_calls": [], "cost_usd": 0.01, "latency_s": 1.0, "cache_read_tokens": 0,
            "error": None if status != "error" else "LLMError: 실패"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    seen = []

    def fake_run_turn(session, question, corpus, cfg, log_dir=None):
        seen.append((session.id, question, session.customer))
        session.turns.append({"question": question, "status": "answered", "answer_markdown": "답"})
        return _result()

    monkeypatch.setattr(appmod, "run_turn", fake_run_turn)
    app = appmod.create_app(corpus=object(), cfg=CFG, log_dir=tmp_path)
    with TestClient(app) as c:
        c.seen = seen
        yield c


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "상담" in r.text


def test_customers_list(client):
    r = client.get("/api/customers").json()
    assert [c["id"] for c in r] == ["C001", "C002", "C003"] and r[0]["riders"]


def test_session_then_chat(client):
    sid = client.post("/api/session", json={"customer_id": "C001"}).json()["session_id"]
    r = client.post("/api/chat", json={"session_id": sid, "message": "크라운 보험금 나와요?"})
    assert r.status_code == 200 and r.json()["status"] == "answered"
    assert r.json()["hits"][0]["text"] == "원문"
    assert client.seen[0][0] == sid and client.seen[0][2]["id"] == "C001"
    st = client.get(f"/api/session/{sid}").json()
    assert st["customer"]["id"] == "C001" and len(st["turns"]) == 1


def test_session_without_customer(client):
    sid = client.post("/api/session", json={}).json()["session_id"]
    client.post("/api/chat", json={"session_id": sid, "message": "q"})
    assert client.seen[0][2] is None


def test_unknown_customer_400(client):
    assert client.post("/api/session", json={"customer_id": "X"}).status_code == 400


def test_chat_unknown_session_404(client):
    assert client.post("/api/chat", json={"session_id": "nope", "message": "q"}).status_code == 404


def test_chat_empty_message_422(client):
    sid = client.post("/api/session", json={}).json()["session_id"]
    assert client.post("/api/chat", json={"session_id": sid, "message": "   "}).status_code == 422


def test_chat_too_long_message_422(client):
    sid = client.post("/api/session", json={}).json()["session_id"]
    assert client.post("/api/chat", json={"session_id": sid, "message": "가" * 2001}).status_code == 422


def test_chat_api_llm_error(monkeypatch, tmp_path):
    monkeypatch.setattr(appmod, "run_turn", lambda *a, **k: _result("error"))
    with TestClient(appmod.create_app(corpus=object(), cfg=CFG, log_dir=tmp_path)) as c:
        sid = c.post("/api/session", json={}).json()["session_id"]
        r = c.post("/api/chat", json={"session_id": sid, "message": "q"})
        assert r.status_code == 200 and r.json()["status"] == "error" and "실패" in r.json()["error"]


def test_end_session(client):
    sid = client.post("/api/session", json={}).json()["session_id"]
    r = client.post(f"/api/session/{sid}/end")
    assert r.status_code == 200 and "summary" in r.json()


def test_import_does_not_load_models(monkeypatch):
    import chatbot.corpus

    monkeypatch.setattr(chatbot.corpus.Corpus, "load", classmethod(lambda cls, cfg: pytest.fail("import 때 로드하면 안 됨")))
    sys.modules.pop("chatbot.app", None)
    import chatbot.app  # noqa: F401
