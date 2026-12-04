"""상담 이력 자동 요약 (선택 기법 1): 상담 종료 때 전체 대화를 Haiku에 보내 확인한 내용·안내한 사항·남은 확인 사항을 받는다.

- 최근 3턴이 아니라 전체 턴을 본다(요약은 대화 전체가 대상).
- 대화에서 인용한 조항에 [S1], [S2] 번호를 붙여 보여 주고, 모델은 번호(refs)만 고른다.
  코드가 번호를 쪽·조항으로 바꾸고 대화에 없던 번호는 버린다 → 요약의 인용은 모두 실제 대화에서 인용한 조항이다.
- 출력은 JSON Schema로 고정(Structured Outputs). 프롬프트는 chatbot/prompts/summary.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from chatbot import prompts
from chatbot.llm import Usage, call_json
from chatbot.state import Session
from chatbot.steps import FAST_MAX_TOKENS

SECTIONS = (("confirmed", "확인한 내용"), ("guided", "안내한 사항"), ("todo", "남은 확인 사항"))
_ITEM = {"type": "object",
         "properties": {"text": {"type": "string"}, "refs": {"type": "array", "items": {"type": "string"}}},
         "required": ["text", "refs"], "additionalProperties": False}
SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "array", "items": _ITEM} for k, _ in SECTIONS},
    "required": [k for k, _ in SECTIONS],
    "additionalProperties": False,
}


def _sources(session: Session) -> dict[str, dict]:
    """대화에서 인용한 조항을 (쪽, 조항) 기준으로 한 번씩 모아 S1, S2… 번호를 붙인다."""
    out: dict[str, dict] = {}
    seen: set[tuple] = set()
    for t in session.turns:
        for c in t.get("citations") or []:
            key = (c.get("page"), c.get("clause") or "")
            if key in seen:
                continue
            seen.add(key)
            out[f"S{len(out) + 1}"] = {"page": c.get("page"), "clause": c.get("clause") or "", "quote": c.get("quote", "")}
    return out


def transcript_markdown(session: Session, sources: dict[str, dict]) -> str:
    parts = []
    c = session.customer
    if c:
        parts.append(f"# 고객 계약\n- 고객: {c.get('name', c.get('id'))} (가상)\n- 계약일: {c.get('contract_date')}\n"
                     f"- 가입 특약: {', '.join(c.get('riders', [])) or '(없음)'}")
    facts = session.state.get("facts", [])
    if facts:
        parts.append("# 대화 중 확인된 사실\n" + "\n".join(f"- {f}" for f in facts))
    key_of = {(s["page"], s["clause"]): sid for sid, s in sources.items()}
    turns = []
    for i, t in enumerate(session.turns, 1):
        refs = [key_of[(c.get("page"), c.get("clause") or "")] for c in t.get("citations") or []]
        refs = list(dict.fromkeys(refs))
        turns.append(f"## {i}턴\n- 상담사: {t['question']}\n- 챗봇({t.get('status', '')}): {t.get('answer_markdown', '')}"
                     + (f"\n- 이 턴의 인용: {', '.join(f'[{r}]' for r in refs)}" if refs else ""))
    parts.append("# 대화 전체\n" + "\n\n".join(turns))
    if sources:
        parts.append("# 대화에서 인용한 조항\n" + "\n".join(
            f"- [{sid}] p.{s['page']} {s['clause']}: \"{s['quote']}\"" for sid, s in sources.items()))
    else:
        parts.append("# 대화에서 인용한 조항\n(없음)")
    return "\n\n".join(parts)


def summarize(session: Session, model: str) -> tuple[dict, Usage]:
    """반환: {confirmed|guided|todo: [{text, sources: [{page, clause}]}], dropped_refs: [...]}와 사용량."""
    empty = {k: [] for k, _ in SECTIONS}
    if not session.turns:
        return {**empty, "dropped_refs": []}, Usage()
    sources = _sources(session)
    raw, usage = call_json(model, prompts.load("summary"), transcript_markdown(session, sources), SUMMARY_SCHEMA,
                           max_tokens=FAST_MAX_TOKENS)
    out: dict = {}
    dropped: list[str] = []
    for k, _ in SECTIONS:
        items = []
        for it in raw.get(k, []):
            srcs = []
            for r in dict.fromkeys(it.get("refs", [])):
                if r in sources:
                    srcs.append({"page": sources[r]["page"], "clause": sources[r]["clause"]})
                else:
                    dropped.append(r)
            if it.get("text", "").strip():
                items.append({"text": it["text"].strip(), "sources": _merge_same_article(srcs)})
        out[k] = items
    out["dropped_refs"] = dropped
    return out, usage


_ARTICLE = re.compile(r"^\s*(제\d+조(?:의\d+)?)")


def _merge_same_article(srcs: list[dict]) -> list[dict]:
    """같은 쪽의 같은 조(예: '제4조 ⑮'와 '제4조(보험금 지급에 관한 세부규정)')는 한 번만 남긴다(먼저 나온 것)."""
    out, seen = [], set()
    for s in srcs:
        m = _ARTICLE.match(s.get("clause") or "")
        key = (s["page"], m.group(1) if m else s.get("clause"))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def to_markdown(s: dict) -> str:
    lines = []
    for k, title in SECTIONS:
        lines.append(f"## {title}")
        items = s.get(k) or []
        if not items:
            lines.append("(없음)")
        for it in items:
            src = ", ".join(f"p.{x['page']} {x['clause']}".strip() for x in it.get("sources", []))
            lines.append(f"- {it['text']}" + (f" ({src})" if src else ""))
    return "\n".join(lines)


def save(s: dict, session_id: str, log_dir: Path) -> Path:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    p = Path(log_dir) / f"{session_id}.summary.json"
    p.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
