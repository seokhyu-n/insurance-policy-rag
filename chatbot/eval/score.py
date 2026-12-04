"""멀티턴 평가 채점.

자동 채점(턴마다):
- status_ok: 챗봇 상태(answered/need_info/out_of_scope/no_evidence)가 기대 상태와 같은가
- hit5: 이번 턴 근거(최대 5개+도구 검색분) 중 하나에 정답 근거 2-gram이 70% 이상 들어 있나 (대회와 같은 규칙)
- citation_ok: 답변이 인용한 청크 중 하나가 같은 기준을 만족하나
LLM 판정(Haiku, 0·1·2): 재작성 품질(기대 독립 질문과 같은 대상·조건인가), 답변 품질(근거대로 맞게 답했나)
"""

from __future__ import annotations

from chatbot import prompts
from chatbot.llm import call_json
from rag.evaluate import bigram_coverage

THRESHOLD = 0.7
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "enum": [0, 1, 2]}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
    "additionalProperties": False,
}


def _has_evidence(quote: str, text: str) -> bool:
    return bigram_coverage(quote, text) >= THRESHOLD


def score_turn(turn: dict, result: dict) -> dict:
    quote = turn.get("evidence_quote") or ""
    out = {"status_ok": result.get("status") == turn["expected_status"], "hit5": None, "citation_ok": None}
    if quote:
        hits = {h["chunk_id"]: h for h in result.get("hits", [])}
        out["hit5"] = any(_has_evidence(quote, h["text"]) for h in hits.values())
        out["citation_ok"] = any(c["chunk_id"] in hits and _has_evidence(quote, hits[c["chunk_id"]]["text"])
                                 for c in result.get("citations", []))
    return out


def judge_rewrite(standalone: str, expected: str, model: str) -> dict:
    user = f"# 기대 독립 질문\n{expected}\n\n# 챗봇이 만든 독립 질문\n{standalone}"
    return call_json(model, prompts.load("eval_rewrite"), user, JUDGE_SCHEMA, max_tokens=4096)[0]


def judge_answer(turn: dict, result: dict, model: str) -> dict:
    cites = ", ".join(f"p.{c['page']} {c.get('clause', '')}" for c in result.get("citations", [])) or "(인용 없음)"
    user = (f"# 질문\n{turn['question']}\n\n# 기대 상태\n{turn['expected_status']}\n\n"
            f"# 정답 근거\n{turn.get('evidence_quote') or '(없음)'}\n\n"
            f"# 챗봇 답변 (상태 {result.get('status')})\n{result.get('answer_markdown', '')}\n"
            f"되묻기: {result.get('follow_up_question', '')}\n인용: {cites}")
    return call_json(model, prompts.load("eval_answer"), user, JUDGE_SCHEMA, max_tokens=4096)[0]


def _rate(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarize(rows: list[dict]) -> dict:
    return {"n_turns": len(rows), "status_acc": _rate(rows, "status_ok"), "hit5": _rate(rows, "hit5"),
            "citation_acc": _rate(rows, "citation_ok"), "rewrite_avg": _rate(rows, "rewrite"),
            "quality_avg": _rate(rows, "quality")}
