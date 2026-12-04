"""chatbot.steps: ② 재작성, ③ 의도 분류, ⑤ 근거 판정. call_json을 가짜로 바꿔 넘긴 인자를 본다."""

import pytest

from chatbot import steps
from chatbot.llm import Usage
from chatbot.state import Session

HITS = [{"chunk_id": "c00100", "text": "회사는 크라운치료를 받은 경우 보험금을 지급합니다.", "page": 40, "page_end": 41,
         "rider": "크라운치료보장특약A10", "clause": "제3조(보험금의 지급사유)", "score": 2.1},
        {"chunk_id": "c00200", "text": "조항 이름이 없는 글", "page": 10, "page_end": 10, "rider": None, "clause": None,
         "score": 1.0}]


@pytest.fixture
def fake_call(monkeypatch):
    seen = {}

    def install(result):
        def call_json(model, system, user, schema, **kw):
            seen.update(model=model, system=system, user=user, schema=schema)
            return result, Usage(cost_usd=0.001)

        monkeypatch.setattr(steps, "call_json", call_json)
        return seen

    return install


def test_rewrite_prompt_contains_recent_turns(fake_call):
    seen = fake_call({"standalone_question": "골절로 수술한 경우 수술비", "missing_info": []})
    sess = Session("s", turns=[{"question": "고객이 골절로 입원했대요. 입원비 보장되나요?", "status": "answered",
                                "answer_markdown": "약관에서 확인되지 않음"}])
    out, u = steps.rewrite(sess, "그럼 수술하면요?", "claude-haiku-5-5")
    assert "골절로 입원" in seen["user"] and "그럼 수술하면요?" in seen["user"]
    assert seen["user"].rstrip().endswith("그럼 수술하면요?")  # 이번 질문이 맨 끝
    assert out["standalone_question"] == "골절로 수술한 경우 수술비" and u.cost_usd == 0.001
    assert seen["model"] == "claude-haiku-5-5"


def test_rewrite_schema_required_fields(fake_call):
    seen = fake_call({"standalone_question": "q", "missing_info": []})
    steps.rewrite(Session("s"), "q", "m")
    assert set(seen["schema"]["required"]) == {"standalone_question", "missing_info"}
    assert seen["schema"]["additionalProperties"] is False


def test_classify_schema_enum(fake_call):
    seen = fake_call({"intent": "보장여부", "rider": None})
    out, _ = steps.classify("크라운치료 보험금 지급 여부", "m")
    assert seen["schema"]["properties"]["intent"]["enum"] == list(steps.INTENTS)
    assert out == {"intent": "보장여부", "rider": None}


def test_classify_unknown_rider_becomes_none(fake_call):
    fake_call({"intent": "보장여부", "rider": "없는특약"})
    out, _ = steps.classify("q", "m")
    assert out["rider"] is None


def test_judge_schema_score_enum(fake_call):
    seen = fake_call({"score": 2, "reason": "충분", "missing": []})
    out, _ = steps.judge("크라운치료 보험금", HITS, "m")
    assert seen["schema"]["properties"]["score"]["enum"] == [0, 1, 2]
    assert "c00100" in seen["user"] and out["score"] == 2


def test_judge_without_hits_is_zero_without_llm(monkeypatch):
    monkeypatch.setattr(steps, "call_json", lambda *a, **k: pytest.fail("근거가 없으면 LLM을 부르지 않는다"))
    out, u = steps.judge("q", [], "m")
    assert out["score"] == 0 and u.cost_usd == 0


def test_evidence_markdown_has_ids_pages_clause():
    md = steps.evidence_markdown(HITS)
    assert "[c00100] p.40~41 제3조(보험금의 지급사유) [크라운치료보장특약A10]" in md
    assert "[c00200] p.10" in md and "None" not in md
    assert "보험금을 지급합니다." in md


def test_fast_steps_leave_room_for_thinking(monkeypatch):
    """v1 d10-3: Haiku 5.5는 생각(thinking)이 켜져 있어 max_tokens 1024가 생각에 다 쓰여 응답이 잘렸다."""
    seen = []

    def call_json(model, system, user, schema, **kw):
        seen.append(kw.get("max_tokens"))
        return {"standalone_question": "q", "missing_info": [], "intent": "기타", "rider": None,
                "score": 1, "reason": "", "missing": []}, Usage()

    monkeypatch.setattr(steps, "call_json", call_json)
    steps.rewrite(Session("s"), "q", "m")
    steps.classify("q", "m")
    steps.judge("q", HITS, "m")
    assert len(seen) == 3 and all(m >= 4096 for m in seen)
