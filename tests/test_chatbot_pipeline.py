"""chatbot.pipeline.run_turn: 8단계 연결과 라우팅. 단계 함수를 모두 가짜로 바꿔 순서·분기만 본다."""

import json

import pytest

from chatbot import pipeline
from chatbot.llm import LLMError, Usage
from chatbot.state import Session

CFG = {"models": {"fast": "haiku", "answer": "sonnet"}, "max_tool_calls": 3, "recent_turns": 3}
HIT = {"chunk_id": "c00100", "text": "크라운치료 보험금 지급", "page": 40, "page_end": 40, "rider": None,
       "clause": "제3조(보험금의 지급사유)", "score": 2.0}


def _answer(status="answered"):
    return {"answer_status": status, "conditions": [], "answer_markdown": "답 [1]",
            "citations": [{"chunk_id": "c00100", "page": 40, "clause": "제3조", "quote": "q"}] if status == "answered" else [],
            "follow_up_question": "", "customer_script": "고객 안내",
            "state_update": {"product_or_rider": "크라운치료보장특약A10", "topic": "크라운", "facts": ["충치"]}}


class FakeCorpus:
    can_escalate = True

    def __init__(self):
        self.calls = []

    def search(self, query, k=5, rider=None, escalate=False):
        self.calls.append({"query": query, "rider": rider, "escalate": escalate})
        return [dict(HIT)]


@pytest.fixture
def fx(monkeypatch):
    rec = {"rewrite": [], "classify": 0, "tool_loop": 0, "judge": [], "generate": []}
    opts = {"missing": [], "intent": "보장여부", "tool_calls": True, "judge_scores": [2], "gen_error": False,
            "status": "answered"}

    def rewrite(session, question, model, n_recent=3):
        rec["rewrite"].append([t["question"] for t in session.turns])
        return {"standalone_question": f"독립:{question}", "missing_info": opts["missing"]}, Usage(cost_usd=0.001)

    def classify(standalone, model):
        rec["classify"] += 1
        return {"intent": opts["intent"], "rider": None}, Usage(cost_usd=0.001)

    def tool_loop(model, system, user, tools, execute, max_calls=3):
        rec["tool_loop"] += 1
        calls = []
        if opts["tool_calls"]:
            out = execute("search_policy", {"query": "크라운", "rider": None})
            calls.append({"name": "search_policy", "input": {"query": "크라운", "rider": None}, "output": out,
                          "error": None})
        return calls, Usage(cost_usd=0.01, cache_read_tokens=500)

    def judge(standalone, hits, model):
        i = len(rec["judge"])
        rec["judge"].append([h["chunk_id"] for h in hits])
        s = opts["judge_scores"][min(i, len(opts["judge_scores"]) - 1)]
        return {"score": s, "reason": "r", "missing": []}, Usage(cost_usd=0.001)

    def generate(session, standalone, intent, hits, judge_result, model, n_recent=3):
        rec["generate"].append(judge_result["score"])
        if opts["gen_error"]:
            raise LLMError("API 실패")
        return _answer(opts["status"]), Usage(cost_usd=0.02)

    for name, f in [("rewrite", rewrite), ("classify", classify), ("tool_loop", tool_loop), ("judge", judge),
                    ("generate", generate)]:
        monkeypatch.setattr(pipeline, name, f)
    return rec, opts


def test_answered_turn_full_path(fx):
    rec, _ = fx
    corpus, sess = FakeCorpus(), Session("s1")
    r = pipeline.run_turn(sess, "크라운 보험금 나와요?", corpus, CFG)
    assert r["status"] == "answered" and r["citations"][0]["chunk_id"] == "c00100"
    assert r["standalone_question"] == "독립:크라운 보험금 나와요?" and r["intent"]["intent"] == "보장여부"
    assert r["escalated"] is False and r["error"] is None and r["judge"]["score"] == 2
    assert abs(r["cost_usd"] - 0.033) < 1e-9 and r["cache_read_tokens"] == 500
    assert [h["chunk_id"] for h in r["hits"]] == ["c00100"] and r["customer_script"] == "고객 안내"
    assert sess.state["product_or_rider"] == "크라운치료보장특약A10"


def test_followup_uses_previous_topic(fx):
    rec, _ = fx
    corpus, sess = FakeCorpus(), Session("s1")
    pipeline.run_turn(sess, "골절로 입원했대요", corpus, CFG)
    r = pipeline.run_turn(sess, "그럼 수술하면요?", corpus, CFG)
    assert rec["rewrite"][1] == ["골절로 입원했대요"]
    assert r["standalone_question"] == "독립:그럼 수술하면요?"
    assert [t["question"] for t in sess.turns] == ["골절로 입원했대요", "그럼 수술하면요?"]


def test_missing_info_asks_back_without_search(fx):
    rec, opts = fx
    opts["missing"] = ["어떤 치료인지"]
    corpus = FakeCorpus()
    r = pipeline.run_turn(Session("s"), "이 치료 얼마예요?", corpus, CFG)
    assert r["status"] == "need_info" and "어떤 치료인지" in r["follow_up_question"]
    assert corpus.calls == [] and rec["tool_loop"] == 0 and rec["generate"] == []


def test_out_of_scope_skips_search(fx):
    rec, opts = fx
    opts["intent"] = "약관외"
    corpus = FakeCorpus()
    r = pipeline.run_turn(Session("s"), "다른 회사랑 비교하면요?", corpus, CFG)
    assert r["status"] == "out_of_scope" and r["answer_markdown"]
    assert corpus.calls == [] and rec["tool_loop"] == 0 and rec["generate"] == []


def test_judge_zero_escalates_once(fx):
    rec, opts = fx
    opts["judge_scores"] = [0, 0]
    corpus = FakeCorpus()
    r = pipeline.run_turn(Session("s"), "q", corpus, CFG)
    assert [c["escalate"] for c in corpus.calls] == [False, True]  # 도구 검색 1번 + 다시 검색 1번
    assert len(rec["judge"]) == 2 and rec["generate"] == [0] and r["escalated"] is True


def test_judge_zero_then_good_after_escalation(fx):
    rec, opts = fx
    opts["judge_scores"] = [0, 2]
    r = pipeline.run_turn(Session("s"), "q", FakeCorpus(), CFG)
    assert rec["generate"] == [2] and r["escalated"] is True and r["judge"]["score"] == 2


def test_no_tool_call_falls_back_to_search(fx):
    rec, opts = fx
    opts["tool_calls"] = False
    corpus = FakeCorpus()
    r = pipeline.run_turn(Session("s"), "q", corpus, CFG)
    assert corpus.calls == [{"query": "독립:q", "rider": None, "escalate": False}]
    assert r["hits"][0]["chunk_id"] == "c00100"


def test_llm_failure_returns_error_turn(fx):
    _, opts = fx
    opts["gen_error"] = True
    sess = Session("s")
    r = pipeline.run_turn(sess, "q", FakeCorpus(), CFG)
    assert r["status"] == "error" and "API 실패" in r["error"]
    assert r["cost_usd"] > 0  # 그때까지 쓴 비용은 남긴다
    assert len(sess.turns) == 1  # 실패한 턴도 기록(화면에 보이도록)


def test_search_failure_returns_error_turn(fx):
    _, opts = fx
    opts["tool_calls"] = False

    class Broken(FakeCorpus):
        def search(self, *a, **k):
            raise RuntimeError("GPU 메모리 부족")

    r = pipeline.run_turn(Session("s"), "q", Broken(), CFG)
    assert r["status"] == "error" and "GPU" in r["error"]


def test_turn_appended_and_logged(fx, tmp_path):
    sess = Session("abc")
    pipeline.run_turn(sess, "q", FakeCorpus(), CFG, log_dir=tmp_path)
    lines = (tmp_path / "abc.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["question"] == "q"
    assert len(sess.turns) == 1


def test_out_of_scope_wins_over_missing_info(fx):
    """약관 밖 질문(타사 비교)에 '타사 상품명을 알려 주세요'라고 되묻지 않고 답변 불가로 안내한다(12/2 화면 확인 중 발견)."""
    rec, opts = fx
    opts["missing"] = ["비교 대상 타사 상품명"]
    opts["intent"] = "약관외"
    corpus = FakeCorpus()
    r = pipeline.run_turn(Session("s"), "다른 회사 치아보험이랑 비교하면 어디가 나아요?", corpus, CFG)
    assert r["status"] == "out_of_scope" and r["follow_up_question"] == ""
    assert corpus.calls == [] and rec["tool_loop"] == 0


def test_judge_zero_without_escalate_skips_research(fx):
    """v3: 비상 재검색을 끄면(can_escalate False) 0점이어도 다시 검색하지 않고 그 근거로 답한다."""
    rec, opts = fx
    opts["judge_scores"] = [0]
    corpus = FakeCorpus()
    corpus.can_escalate = False
    r = pipeline.run_turn(Session("s"), "q", corpus, CFG)
    assert [c["escalate"] for c in corpus.calls] == [False]
    assert len(rec["judge"]) == 1 and rec["generate"] == [0] and r["escalated"] is False


def test_usage_recorded_per_step(fx):
    """Prefix cache 측정: 단계별로 입력·cache 읽기/쓰기 토큰과 비용을 따로 남긴다."""
    r = pipeline.run_turn(Session("s"), "크라운 보험금?", FakeCorpus(), CFG)
    assert list(r["steps"]) == ["rewrite", "classify", "tool_loop", "judge", "answer"]
    tl = r["steps"]["tool_loop"]
    assert tl["cache_read_tokens"] == 500 and tl["cost_usd"] == 0.01
    assert set(tl) >= {"input_tokens", "cache_read_tokens", "cache_write_tokens", "cost_usd", "latency_s", "disk_cached"}
    assert r["cache_write_tokens"] == sum(s["cache_write_tokens"] for s in r["steps"].values())
    assert r["input_tokens"] == sum(s["input_tokens"] for s in r["steps"].values())


def test_steps_only_for_steps_that_ran(fx):
    fx[1]["missing"] = ["치료 날짜"]
    r = pipeline.run_turn(Session("s"), "보험금?", FakeCorpus(), CFG)
    assert list(r["steps"]) == ["rewrite", "classify"]


def test_hits_carry_highlights_for_cited_quote(fx, monkeypatch):
    """근거 하이라이트: 인용한 청크의 원문에 quote 위치가 붙는다(LLM 호출 추가 없음)."""
    r = pipeline.run_turn(Session("s"), "크라운 보험금?", FakeCorpus(), CFG)
    h = r["hits"][0]
    assert h["chunk_id"] == "c00100" and "highlights" in h
    monkeypatch.setattr(pipeline, "generate", lambda *a, **k: ({**_answer(), "citations": [
        {"chunk_id": "c00100", "page": 40, "clause": "제3조", "quote": "보험금 지급"}]}, Usage()))
    r = pipeline.run_turn(Session("s2"), "크라운 보험금?", FakeCorpus(), CFG)
    h = r["hits"][0]
    assert [h["text"][a:b] for a, b in h["highlights"]] == ["보험금 지급"]


def test_progress_events_in_order(fx):
    """단계 진행 표시: 단계가 끝날 때마다 on_event로 알린다(답변 내용은 그대로)."""
    ev = []
    r = pipeline.run_turn(Session("s"), "크라운 보험금?", FakeCorpus(), CFG, on_event=lambda k, d: ev.append((k, d)))
    kinds = [k for k, _ in ev]
    assert kinds == ["rewrite", "classify", "search", "tool", "judge", "answer"]
    assert ev[0][1]["standalone_question"] == "독립:크라운 보험금?"
    assert ev[1][1]["intent"] == "보장여부"
    assert ev[3][1] == {"name": "search_policy", "input": {"query": "크라운", "rider": None}}
    assert ev[4][1]["score"] == 2
    assert r["status"] == "answered"


def test_progress_events_stop_early_when_asking_back(fx):
    fx[1]["missing"] = ["치료 날짜"]
    ev = []
    pipeline.run_turn(Session("s"), "보험금?", FakeCorpus(), CFG, on_event=lambda k, d: ev.append(k))
    assert ev == ["rewrite", "classify"]


def test_progress_event_error_does_not_break_turn(fx):
    def boom(kind, data):
        raise RuntimeError("화면 연결 끊김")

    r = pipeline.run_turn(Session("s"), "크라운 보험금?", FakeCorpus(), CFG, on_event=boom)
    assert r["status"] == "answered" and r["error"] is None
