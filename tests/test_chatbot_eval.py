"""chatbot.eval: 멀티턴 평가셋 형식과 턴 채점. LLM 판정은 가짜로."""

import json
from pathlib import Path

import pytest

from chatbot.eval import score as sc
from tests.needs import needs_policy

ROOT = Path(__file__).resolve().parent.parent
CONV = ROOT / "chatbot" / "eval" / "conversations.json"

TURN = {"question": "충치로 크라운 씌우면 나와요?", "expected_status": "answered",
        "expected_standalone": "치아우식증으로 크라운치료를 받은 경우 보험금 지급 여부",
        "evidence_quote": "크라운치료보장개시일 이후에 크라운치료를 진단확정 받고", "rider": "크라운치료보장특약A10"}


def _result(status="answered", hit_text="…크라운치료보장개시일 이후에 크라운치료를 진단확정 받고, 보험기간 중…", cite=True):
    hits = [{"chunk_id": "c1", "text": "관계없는 글", "page": 1, "page_end": 1},
            {"chunk_id": "c2", "text": hit_text, "page": 122, "page_end": 122}]
    return {"status": status, "hits": hits,
            "citations": [{"chunk_id": "c2", "page": 122, "clause": "제3조", "quote": "q"}] if cite else []}


def test_score_turn_status_and_hit():
    s = sc.score_turn(TURN, _result())
    assert s == {"status_ok": True, "hit5": True, "citation_ok": True}


def test_score_turn_wrong_status_and_miss():
    s = sc.score_turn(TURN, _result(status="need_info", hit_text="전혀 다른 조항", cite=False))
    assert s == {"status_ok": False, "hit5": False, "citation_ok": False}


def test_score_turn_cited_only_unrelated_chunk():
    r = _result()
    r["citations"] = [{"chunk_id": "c1", "page": 1, "clause": "", "quote": ""}]
    assert sc.score_turn(TURN, r)["citation_ok"] is False


def test_score_turn_none_without_quote():
    t = {**TURN, "evidence_quote": "", "expected_status": "out_of_scope"}
    s = sc.score_turn(t, {"status": "out_of_scope", "hits": [], "citations": []})
    assert s == {"status_ok": True, "hit5": None, "citation_ok": None}


def test_summarize_rates():
    rows = [{"status_ok": True, "hit5": True, "citation_ok": False, "rewrite": 2, "quality": 1},
            {"status_ok": False, "hit5": None, "citation_ok": None, "rewrite": 1, "quality": None}]
    s = sc.summarize(rows)
    assert s["n_turns"] == 2 and s["status_acc"] == 0.5 and s["hit5"] == 1.0 and s["citation_acc"] == 0.0
    assert s["rewrite_avg"] == 1.5 and s["quality_avg"] == 1.0


def test_llm_judges_use_schema(monkeypatch):
    seen = []

    def call_json(model, system, user, schema, **kw):
        seen.append(schema)
        return {"score": 2, "reason": "r"}, None

    monkeypatch.setattr(sc, "call_json", call_json)
    assert sc.judge_rewrite("독립 질문", TURN["expected_standalone"], "m")["score"] == 2
    assert sc.judge_answer(TURN, {"answer_markdown": "답", "status": "answered", "citations": []}, "m")["score"] == 2
    assert all(s["properties"]["score"]["enum"] == [0, 1, 2] for s in seen)


@pytest.mark.skipif(not CONV.exists(), reason="평가셋을 아직 만들지 않음")
@needs_policy
def test_conversations_schema():
    from rag.evaluate import normalize
    from rag.parse import parse

    convs = json.loads(CONV.read_text(encoding="utf-8"))
    assert len(convs) >= 10
    text = normalize("".join(p["text"] for p in parse("pymupdf4llm")))
    statuses = {"answered", "need_info", "out_of_scope", "no_evidence"}
    for c in convs:
        assert len(c["turns"]) >= 3, c["id"]
        for t in c["turns"]:
            assert t["expected_status"] in statuses, (c["id"], t)
            if t.get("evidence_quote"):
                assert normalize(t["evidence_quote"]) in text, (c["id"], t["evidence_quote"][:40])


def test_eval_judges_leave_room_for_thinking(monkeypatch):
    seen = []

    def call_json(model, system, user, schema, **kw):
        seen.append(kw.get("max_tokens"))
        return {"score": 1, "reason": ""}, None

    monkeypatch.setattr(sc, "call_json", call_json)
    sc.judge_rewrite("a", "b", "m")
    sc.judge_answer(TURN, {"answer_markdown": "", "status": "answered", "citations": []}, "m")
    assert all(m >= 4096 for m in seen)
