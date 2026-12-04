"""chatbot.summary: 상담 종료 때 상담 이력 요약 (선택 기법 1). call_json을 가짜로 바꿔 넘긴 인자와 후처리를 본다."""

import json

import pytest

from chatbot import summary
from chatbot.llm import Usage
from chatbot.state import Session

C1 = {"chunk_id": "c1", "page": 122, "clause": "제3조(보험금의 지급사유)", "quote": "크라운치료를 받은 경우"}
C2 = {"chunk_id": "c2", "page": 40, "clause": "제5조(보험금을 지급하지 않는 사유)", "quote": "치료 개시일 전"}


def _session(n=5):
    turns = [{"question": f"질문{i}", "standalone": f"독립 질문{i}", "status": "answered",
              "answer_markdown": f"답변{i}", "citations": [C1] if i % 2 == 0 else [C2]} for i in range(n)]
    return Session("s1", customer={"id": "u1", "name": "김가상", "contract_date": "2026-06-01", "riders": ["크라운"]},
                   state={"facts": ["충치 1개"]}, turns=turns)


@pytest.fixture
def fake_call(monkeypatch):
    seen = {}

    def install(result):
        def call_json(model, system, user, schema, **kw):
            seen.update(model=model, system=system, user=user, schema=schema, calls=seen.get("calls", 0) + 1)
            return result, Usage(cost_usd=0.002)

        monkeypatch.setattr(summary, "call_json", call_json)
        return seen

    return install


def test_summarize_uses_all_turns(fake_call):
    """요약은 최근 3턴이 아니라 전체 턴을 본다."""
    seen = fake_call({"confirmed": [], "guided": [], "todo": []})
    summary.summarize(_session(5), "claude-haiku-5-5")
    for i in range(5):
        assert f"질문{i}" in seen["user"] and f"답변{i}" in seen["user"]
    assert "김가상" in seen["user"] and "2026-06-01" in seen["user"]
    assert seen["model"] == "claude-haiku-5-5"


def test_sources_listed_once_with_ids(fake_call):
    seen = fake_call({"confirmed": [], "guided": [], "todo": []})
    summary.summarize(_session(4), "m")
    assert seen["user"].count("- [S1] p.") == 1 and seen["user"].count("- [S2] p.") == 1  # 같은 조항은 한 번만 번호
    assert "[S3]" not in seen["user"]
    assert "이 턴의 인용: [S1]" in seen["user"]  # 턴마다 어느 조항을 인용했는지
    assert "p.122" in seen["user"] and "제3조" in seen["user"]


def test_refs_mapped_to_page_and_clause_unknown_dropped(fake_call):
    fake_call({"confirmed": [{"text": "고객은 충치 1개", "refs": []}],
               "guided": [{"text": "크라운은 보장", "refs": ["S1", "S9"]}],
               "todo": [{"text": "치료일 확인", "refs": []}]})
    out, u = summary.summarize(_session(2), "m")
    g = out["guided"][0]
    assert g["text"] == "크라운은 보장"
    assert g["sources"] == [{"page": 122, "clause": "제3조(보험금의 지급사유)"}]  # 대화에 없는 S9는 버림
    assert out["dropped_refs"] == ["S9"]
    assert u.cost_usd == 0.002


def test_empty_session_no_llm_call(fake_call):
    seen = fake_call({"confirmed": [{"text": "지어낸 것", "refs": []}], "guided": [], "todo": []})
    out, u = summary.summarize(Session("s0"), "m")
    assert out["confirmed"] == [] and out["guided"] == [] and out["todo"] == []
    assert "calls" not in seen and u.cost_usd == 0


def test_schema_is_strict():
    s = summary.SUMMARY_SCHEMA
    assert s["additionalProperties"] is False and set(s["required"]) == {"confirmed", "guided", "todo"}
    item = s["properties"]["guided"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == {"text", "refs"}


def test_summary_markdown():
    md = summary.to_markdown({"confirmed": [{"text": "a", "sources": []}],
                              "guided": [{"text": "b", "sources": [{"page": 122, "clause": "제3조"}]}],
                              "todo": []})
    assert "확인한 내용" in md and "- b (p.122 제3조)" in md and "(없음)" in md


def test_save_summary(tmp_path):
    p = summary.save({"confirmed": []}, "s1", tmp_path)
    assert json.loads(p.read_text(encoding="utf-8")) == {"confirmed": []}
    assert p.name == "s1.summary.json"


def test_same_article_on_same_page_merged(fake_call):
    """답변이 같은 조를 '제4조 ⑮', '제4조(…)'처럼 다르게 적어도 요약 항목에는 한 번만."""
    a = {"chunk_id": "a", "page": 125, "clause": "제4조 ⑮", "quote": "q"}
    b = {"chunk_id": "b", "page": 125, "clause": "제4조(보험금 지급에 관한 세부규정)", "quote": "q"}
    c = {"chunk_id": "c", "page": 126, "clause": "제4조 ⑯", "quote": "q"}
    sess = Session("s", turns=[{"question": "q", "status": "answered", "answer_markdown": "a", "citations": [a, b, c]}])
    fake_call({"confirmed": [], "guided": [{"text": "t", "refs": ["S1", "S2", "S3"]}], "todo": []})
    out, _ = summary.summarize(sess, "m")
    assert out["guided"][0]["sources"] == [{"page": 125, "clause": "제4조 ⑮"}, {"page": 126, "clause": "제4조 ⑯"}]
