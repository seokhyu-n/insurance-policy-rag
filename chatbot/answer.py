"""④ 약관 검색 도구(Function calling)와 ⑥⑦ 답변 생성(Structured Outputs), 앱의 인용 검증.

- 도구는 strict(입력이 스키마와 정확히 맞음). LLM은 언제·무엇을 검색할지만 정하고 실행은 앱이 한다(p.67).
- 답변은 도구 없는 새 요청으로 만든다: 대화 상태 + 최근 턴 + 판정 + 근거 + 질문(맨 끝)만 보낸다(Context Engineering).
- 인용 검증: 이번 턴에 실제로 검색한 청크·쪽 범위 안의 인용만 남긴다. 검색 안 한 조항을 인용하는 것을 코드로 막는다.
"""

from __future__ import annotations

import json
from typing import Callable

from chatbot import prompts
from chatbot.corpus import get_contract
from chatbot.llm import Usage, call_json
from chatbot.state import Session, context_markdown
from chatbot.steps import evidence_markdown

ANSWER_MAX_TOKENS = 8000  # Sonnet 5.5는 생각(thinking)이 켜져 있어 넉넉히
ANSWER_EFFORT = "medium"  # 통화 중 사용이라 속도 우선. 품질은 평가로 확인

TOOLS = [
    {
        "name": "search_policy",
        "description": "치아보험 약관에서 질문에 답하는 조항을 찾는다. 반환: 조항 Top-5(chunk_id, 쪽, 조항 이름, 특약, 원문). "
                       "쟁점이 여러 개면 쟁점마다 따로 부른다. 질문이 특정 특약을 가리키면 rider에 특약 이름, 아니면 null. "
                       "이번 턴 도구 호출은 모두 합쳐 3번까지.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "약관 용어로 쓴 짧은 검색어"},
                           "rider": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "특약 이름 또는 null"}},
            "required": ["query", "rider"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_clause",
        "description": "search_policy 결과의 조건이 잘려 보일 때 그 chunk_id의 앞뒤 원문을 이어 가져온다.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"chunk_id": {"type": "string"}},
            "required": ["chunk_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_contract",
        "description": "고객 계약 정보(가입 특약, 계약일)를 가져온다. 대화에 customer_id가 있고 답에 필요할 때만.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
            "additionalProperties": False,
        },
    },
]

STATUSES = ["answered", "need_info", "out_of_scope", "no_evidence"]
_str = {"type": "string"}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_status": {"type": "string", "enum": STATUSES},
        "conditions": {"type": "array", "items": {
            "type": "object",
            "properties": {"condition": _str, "met": {"type": "string", "enum": ["yes", "no", "unknown"]}, "chunk_id": _str},
            "required": ["condition", "met", "chunk_id"], "additionalProperties": False}},
        "answer_markdown": _str,
        "citations": {"type": "array", "items": {
            "type": "object",
            "properties": {"chunk_id": _str, "page": {"type": "integer"}, "clause": _str, "quote": _str},
            "required": ["chunk_id", "page", "clause", "quote"], "additionalProperties": False}},
        "follow_up_question": _str,
        "customer_script": _str,
        "state_update": {
            "type": "object",
            "properties": {"product_or_rider": _str, "topic": _str, "facts": {"type": "array", "items": _str}},
            "required": ["product_or_rider", "topic", "facts"], "additionalProperties": False},
    },
    "required": ["answer_status", "conditions", "answer_markdown", "citations", "follow_up_question",
                 "customer_script", "state_update"],
    "additionalProperties": False,
}


def _public(h: dict) -> dict:
    return {k: h.get(k) for k in ("chunk_id", "page", "page_end", "clause", "rider", "text")}


def make_executor(corpus, collected: dict[str, dict]) -> Callable[[str, dict], str]:
    """도구 이름·입력을 받아 실제로 실행하고 결과를 JSON 문자열로 돌려준다. 찾은 청크는 collected에 모은다."""

    def run(name: str, inp: dict) -> str:
        if name == "search_policy":
            hits = corpus.search(inp["query"], k=5, rider=inp.get("rider"))
            for h in hits:
                collected.setdefault(h["chunk_id"], h)
            return json.dumps([_public(h) for h in hits], ensure_ascii=False)
        if name == "get_clause":
            c = corpus.get_clause(inp["chunk_id"])
            base = collected.get(inp["chunk_id"], {"rider": None, "score": None})
            collected[inp["chunk_id"]] = {**base, **c}
            return json.dumps(c, ensure_ascii=False)
        if name == "get_contract":
            c = get_contract(inp["customer_id"])
            return json.dumps(c, ensure_ascii=False) if c else "해당 고객 계약 정보가 없습니다"
        raise ValueError(f"알 수 없는 도구 {name!r}")

    return run


def generate(session: Session, standalone: str, intent: dict, hits: list[dict], judge_result: dict, model: str,
             n_recent: int = 3) -> tuple[dict, Usage]:
    user = (f"{context_markdown(session, n_recent)}\n\n"
            f"# 의도\n{intent.get('intent')} (특약: {intent.get('rider') or '지정 없음'})\n\n"
            f"# 근거 판정\n점수 {judge_result.get('score')}/2 — {judge_result.get('reason', '')}"
            f"{' / 확인 안 된 것: ' + ', '.join(judge_result['missing']) if judge_result.get('missing') else ''}\n\n"
            f"# 근거\n{evidence_markdown(hits)}\n\n"
            f"# 질문\n{standalone}")
    return call_json(model, prompts.load("answer"), user, ANSWER_SCHEMA, max_tokens=ANSWER_MAX_TOKENS,
                     effort=ANSWER_EFFORT)


def validate_citations(ans: dict, hits: list[dict]) -> dict:
    """검색된 청크·쪽 범위 안의 인용만 남긴다. answered인데 남는 인용이 없으면 no_evidence로 바꾼다."""
    by_id = {h["chunk_id"]: h for h in hits}
    keep, dropped = [], []
    for c in ans.get("citations", []):
        h = by_id.get(c.get("chunk_id"))
        ok = h is not None and h["page"] <= c.get("page", -1) <= (h.get("page_end") or h["page"])
        (keep if ok else dropped).append(c)
    out = {**ans, "citations": keep, "dropped_citations": dropped}
    if out.get("answer_status") == "answered" and not keep:
        out["answer_status"] = "no_evidence"
    return out
