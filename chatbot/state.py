"""대화 상태(Context Engineering): LLM에는 전체 대화 대신 상태 요약 + 최근 N턴만 보낸다 (강의자료 p.69)."""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_FACTS = 10


@dataclass
class Session:
    id: str
    customer: dict | None = None
    state: dict = field(default_factory=dict)
    turns: list[dict] = field(default_factory=list)  # {question, standalone, status, answer_markdown, citations}


def merge_state(state: dict, update: dict) -> dict:
    """답변의 state_update를 합친다. 문자열은 새 값이 있을 때만 덮어쓰고, facts는 중복 없이 뒤에 붙인다(최대 10개)."""
    out = {**state}
    for k, v in (update or {}).items():
        if k == "facts":
            facts = [f for f in state.get("facts", []) if f not in v] + [f for f in v if f]
            out["facts"] = list(dict.fromkeys(facts))[-MAX_FACTS:]
        elif isinstance(v, str):
            if v.strip():
                out[k] = v.strip()
        elif v is not None:
            out[k] = v
    return out


def context_markdown(session: Session, n_recent: int = 3) -> str:
    parts = []
    c = session.customer
    if c:
        parts.append(f"# 고객 계약\n- 고객: {c.get('name', c.get('id'))} (가상)\n- 계약일: {c.get('contract_date')}\n"
                     f"- 가입 특약: {', '.join(c.get('riders', [])) or '(없음)'}\n- 메모: {c.get('notes', '')}")
    s = session.state
    lines = []
    if s.get("product_or_rider"):
        lines.append(f"- 상품·특약: {s['product_or_rider']}")
    if s.get("topic"):
        lines.append(f"- 상담 주제: {s['topic']}")
    lines += [f"- 확인된 사실: {f}" for f in s.get("facts", [])]
    parts.append("# 대화 상태\n" + ("\n".join(lines) if lines else "(없음)"))
    recent = session.turns[-n_recent:] if n_recent > 0 else []
    if recent:
        body = "\n".join(f"- 상담사: {t['question']}\n  - 챗봇({t.get('status', '')}): {_short(t.get('answer_markdown', ''))}"
                         for t in recent)
    else:
        body = "(없음)"
    parts.append("# 최근 대화\n" + body)
    return "\n\n".join(parts)


def _short(text: str, n: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + "…"
