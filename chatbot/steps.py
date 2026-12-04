"""한 턴의 작은 단계들 (Decomposition · Chaining): ② 질의 재작성, ③ 의도 분류, ⑤ 근거 판정.
모두 빠른 모델(Haiku)에 Structured Outputs로 JSON을 받는다. 프롬프트는 chatbot/prompts/*.md."""

from __future__ import annotations

from chatbot import prompts
from chatbot.llm import Usage, call_json
from chatbot.state import Session, context_markdown

# Haiku 5.5는 생각(thinking)이 켜져 있어 응답 길이 한도를 넉넉히 둔다(v1에서 1024가 생각에 다 쓰여 잘림)
FAST_MAX_TOKENS = 4096
INTENTS = ("보장여부", "지급조건", "면책", "절차", "약관외", "기타")
RIDERS = ("크라운치료보장특약A10", "보철치료보장특약A10", "특정임플란트치조골이식술치료보장특약A10",
          "보험금 대리청구 지정서비스특약Ⅱ", "신한단체취급보험료할인특약Ⅱ", "장애인전용보험전환특약",
          "특정신체부위·질병보장제한부 인수특약", "표준하체인수특약")

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"standalone_question": {"type": "string"}, "missing_info": {"type": "array", "items": {"type": "string"}}},
    "required": ["standalone_question", "missing_info"],
    "additionalProperties": False,
}
CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)},
                   "rider": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    "required": ["intent", "rider"],
    "additionalProperties": False,
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "enum": [0, 1, 2]}, "reason": {"type": "string"},
                   "missing": {"type": "array", "items": {"type": "string"}}},
    "required": ["score", "reason", "missing"],
    "additionalProperties": False,
}


def rewrite(session: Session, question: str, model: str, n_recent: int = 3) -> tuple[dict, Usage]:
    user = f"{context_markdown(session, n_recent)}\n\n# 이번 질문\n{question}"
    return call_json(model, prompts.load("rewrite"), user, REWRITE_SCHEMA, max_tokens=FAST_MAX_TOKENS)


def classify(standalone: str, model: str) -> tuple[dict, Usage]:
    out, u = call_json(model, prompts.load("classify"), f"# 질문\n{standalone}", CLASSIFY_SCHEMA, max_tokens=FAST_MAX_TOKENS)
    if out.get("rider") not in RIDERS:
        out = {**out, "rider": None}
    return out, u


def evidence_markdown(hits: list[dict]) -> str:
    blocks = []
    for h in hits:
        head = f"[{h['chunk_id']}] p.{h['page']}"
        if h.get("page_end") and h["page_end"] != h["page"]:
            head += f"~{h['page_end']}"
        if h.get("clause"):
            head += f" {h['clause']}"
        if h.get("rider"):
            head += f" [{h['rider']}]"
        blocks.append(f"## {head}\n{h['text']}")
    return "\n\n".join(blocks) if blocks else "(검색된 근거 없음)"


def judge(standalone: str, hits: list[dict], model: str) -> tuple[dict, Usage]:
    if not hits:
        return {"score": 0, "reason": "검색된 근거가 없습니다", "missing": []}, Usage()
    user = f"# 근거\n{evidence_markdown(hits)}\n\n# 질문\n{standalone}"
    return call_json(model, prompts.load("judge"), user, JUDGE_SCHEMA, max_tokens=FAST_MAX_TOKENS)
