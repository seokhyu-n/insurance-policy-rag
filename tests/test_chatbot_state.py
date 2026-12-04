"""chatbot.state(대화 상태·최근 턴)와 chatbot.prompts(프롬프트 파일)."""

from chatbot import prompts
from chatbot.state import Session, context_markdown, merge_state


def test_merge_state_keeps_old_when_new_empty():
    old = {"product_or_rider": "크라운치료보장특약A10", "topic": "골절 입원", "facts": []}
    new = merge_state(old, {"product_or_rider": "", "topic": "골절 수술", "facts": []})
    assert new["product_or_rider"] == "크라운치료보장특약A10" and new["topic"] == "골절 수술"
    assert old["topic"] == "골절 입원"  # 원래 dict는 그대로


def test_merge_state_facts_dedup_and_cap():
    s = {"facts": [f"f{i}" for i in range(9)]}
    s = merge_state(s, {"facts": ["f8", "새1", "새2"]})
    assert s["facts"][-2:] == ["새1", "새2"]
    assert s["facts"].count("f8") == 1 and len(s["facts"]) == 10 and s["facts"][0] == "f1"


def test_context_markdown_only_recent_n():
    sess = Session("s1", turns=[{"question": f"질문{i}", "answer_markdown": f"답{i}", "status": "answered"}
                                for i in range(5)])
    md = context_markdown(sess, n_recent=3)
    assert "질문2" in md and "질문4" in md and "질문1" not in md
    assert "# 최근 대화" in md and "# 대화 상태" in md


def test_context_markdown_includes_customer_riders():
    sess = Session("s1", customer={"id": "C001", "name": "김*준", "contract_date": "2024-03-15",
                                   "riders": ["크라운치료보장특약A10"], "notes": "가상"})
    md = context_markdown(sess)
    assert "# 고객 계약" in md and "크라운치료보장특약A10" in md and "2024-03-15" in md


def test_context_markdown_empty_session():
    md = context_markdown(Session("s1"))
    assert "# 고객 계약" not in md and "(없음)" in md


def test_prompts_exist():
    for name in ("rewrite", "classify", "judge", "answer", "summary", "tool_loop"):
        assert prompts.load(name).strip()
    a = prompts.load("answer")
    for sec in ("# 원칙", "# 금지", "# Output format"):
        assert sec in a
