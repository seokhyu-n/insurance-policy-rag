"""chatbot.answer: 도구 정의·실행, 답변 생성(⑥⑦), 인용 검증."""

import json

import pytest

from chatbot import answer
from chatbot.llm import Usage
from chatbot.state import Session

HITS = [{"chunk_id": "c00100", "text": "크라운치료를 받은 경우 보험금을 지급합니다.", "page": 40, "page_end": 41,
         "rider": "크라운치료보장특약A10", "clause": "제3조(보험금의 지급사유)", "score": 2.0}]


def _ans(status="answered", cites=None):
    return {"answer_status": status, "conditions": [], "answer_markdown": "답 [1]",
            "citations": cites if cites is not None else [], "follow_up_question": "", "customer_script": "",
            "state_update": {"product_or_rider": "", "topic": "", "facts": []}}


def _cite(cid="c00100", page=40):
    return {"chunk_id": cid, "page": page, "clause": "제3조(보험금의 지급사유)", "quote": "보험금을 지급합니다"}


def test_validate_keeps_good_citation():
    out = answer.validate_citations(_ans(cites=[_cite()]), HITS)
    assert out["citations"] == [_cite()] and out["answer_status"] == "answered"


def test_validate_drops_unretrieved():
    out = answer.validate_citations(_ans(cites=[_cite(), _cite("c99999")]), HITS)
    assert [c["chunk_id"] for c in out["citations"]] == ["c00100"]
    assert out["dropped_citations"][0]["chunk_id"] == "c99999"


def test_validate_drops_page_out_of_range():
    out = answer.validate_citations(_ans(cites=[_cite(page=41), _cite(page=99)]), HITS)
    assert [c["page"] for c in out["citations"]] == [41]


def test_validate_downgrades_without_citations():
    a = _ans(cites=[_cite("c99999")])
    out = answer.validate_citations(a, HITS)
    assert out["answer_status"] == "no_evidence" and out["citations"] == []
    assert a["answer_status"] == "answered"  # 원래 dict는 안 바뀜


def test_validate_keeps_need_info_without_citations():
    for st in ("need_info", "out_of_scope", "no_evidence"):
        assert answer.validate_citations(_ans(st), HITS)["answer_status"] == st


def test_tools_are_strict():
    names = [t["name"] for t in answer.TOOLS]
    assert names == ["search_policy", "get_clause", "get_contract"]
    for t in answer.TOOLS:
        assert t["strict"] is True and t["input_schema"]["additionalProperties"] is False
        assert set(t["input_schema"]["required"]) == set(t["input_schema"]["properties"])


def test_answer_schema_statuses():
    assert answer.ANSWER_SCHEMA["properties"]["answer_status"]["enum"] == [
        "answered", "need_info", "out_of_scope", "no_evidence"]


class FakeCorpus:
    def __init__(self):
        self.queries = []

    def search(self, query, k=5, rider=None, escalate=False):
        self.queries.append((query, k, rider))
        return [dict(HITS[0])]

    def get_clause(self, chunk_id):
        if chunk_id != "c00100":
            raise KeyError(chunk_id)
        return {"chunk_id": "c00100", "clause": "제3조(보험금의 지급사유)", "page": 39, "page_end": 41,
                "text": "앞 글 크라운치료를 받은 경우 보험금을 지급합니다. 뒤 글"}


def test_executor_collects_hits():
    fc, collected = FakeCorpus(), {}
    run = answer.make_executor(fc, collected)
    out = json.loads(run("search_policy", {"query": "크라운", "rider": None}))
    assert fc.queries == [("크라운", 5, None)]
    assert out[0]["chunk_id"] == "c00100" and "clause" in out[0]
    assert list(collected) == ["c00100"]


def test_executor_get_clause_widens_collected_text():
    fc, collected = FakeCorpus(), {}
    run = answer.make_executor(fc, collected)
    run("search_policy", {"query": "크라운", "rider": None})
    run("get_clause", {"chunk_id": "c00100"})
    assert collected["c00100"]["text"].startswith("앞 글") and collected["c00100"]["page"] == 39


def test_executor_get_contract():
    run = answer.make_executor(FakeCorpus(), {})
    assert json.loads(run("get_contract", {"customer_id": "C001"}))["id"] == "C001"
    assert "없" in run("get_contract", {"customer_id": "X"})


def test_executor_unknown_tool():
    with pytest.raises(ValueError):
        answer.make_executor(FakeCorpus(), {})("delete_all", {})


def test_generate_puts_question_last(monkeypatch):
    seen = {}

    def call_json(model, system, user, schema, **kw):
        seen.update(user=user, schema=schema, model=model)
        return _ans(cites=[_cite()]), Usage(cost_usd=0.01)

    monkeypatch.setattr(answer, "call_json", call_json)
    out, u = answer.generate(Session("s"), "크라운치료 보험금 지급 여부", {"intent": "보장여부", "rider": None}, HITS,
                             {"score": 2, "reason": "충분", "missing": []}, "claude-sonnet-5-5")
    sections = [line for line in seen["user"].splitlines() if line.startswith("# ")]
    assert sections[-1] == "# 질문" and "# 근거" in sections and "# 근거 판정" in sections
    assert seen["user"].rstrip().endswith("크라운치료 보험금 지급 여부")
    assert "c00100" in seen["user"] and seen["schema"] is answer.ANSWER_SCHEMA
    assert out["answer_status"] == "answered" and u.cost_usd == 0.01
