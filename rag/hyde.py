"""HyDE (run19): 질문에 답할 법한 약관 문장을 LLM이 미리 지어 쓰고, 그 글로도 1차 검색을 한다.

질문(고객 말투)과 약관(조항 문체)은 표현이 다르다. 가상의 약관 문장은 실제 조항과 낱말·문체가 비슷해서
바꾼 검색어나 원래 질문이 놓친 조항을 찾을 수 있다(강의 부록 "HyDE · 가설 문서 임베딩").
지은 문장은 검색에만 쓰고 제출하지 않는다. 사실과 달라도 되며(정답을 넣는 것이 아님), 리랭커·LLM 리랭킹은 원래 질문으로 판단한다.

재현성: rag.rewrite와 같이 결과를 data/rewrites/hyde-<model>.json에 저장해 커밋한다. 저장 파일이 있으면 API를 부르지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rag import llm

SYSTEM = """당신은 치아보험 약관을 잘 아는 사람입니다. 고객 질문에 답하는 근거가 될 약관 조항을 약관 문체로 지어 쓰세요.

# 규칙
- 실제 약관 조항처럼 "~합니다", "~한 경우" 같은 조항 문체로 1~2문장, 200자 이내.
- 질문에 나온 특약 이름, 숫자, 기간은 그대로 쓴다.
- 보험 약관에서 쓰는 용어를 쓴다(예: 보험금 지급사유, 보장개시일, 납입최고, 해지환급금, 진단확정, 치수치료).
- 조항 번호는 쓰지 않는다."""

SCHEMA = {
    "type": "object",
    "properties": {"passage": {"type": "string"}},
    "required": ["passage"],
    "additionalProperties": False,
}
STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "rewrites"
_stores: dict[str, dict[str, str]] = {}


def _prompt_id() -> str:
    return hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:12]


def _store_path(model: str) -> Path:
    return STORE_DIR / f"hyde-{model}.json"


def load_store(model: str) -> dict[str, str]:
    p = _store_path(model)
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["passages"] if d.get("prompt_id") == _prompt_id() and d.get("model") == model else {}


def save_store(model: str, passages: dict[str, str]) -> Path:
    p = _store_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model, "prompt_id": _prompt_id(), "passages": dict(sorted(passages.items()))}
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return p


def hyde_text(question: str, model: str = "claude-haiku-5-5") -> str:
    """질문 하나의 가상 약관 문장. 저장 파일에 있으면 그것을 쓰고, 없으면 LLM을 부른다. 실패하면 원래 질문."""
    if model not in _stores:
        _stores[model] = load_store(model)
    if question in _stores[model]:
        return _stores[model][question]
    try:
        # Haiku 5.5는 답하기 전에 생각하므로 512는 모자라 잘렸다(345문항 중 56개). 넉넉히 준다
        res = llm.call(model, SYSTEM, f"질문: {question}", schema=SCHEMA, max_tokens=2048)
    except RuntimeError:
        return question
    t = (res.get("json") or {}).get("passage", "").strip()
    return t or question


def hyde_texts(questions: list[str], cfg: dict) -> list[str]:
    """질문마다 가상 문장을 만들고, 새로 만든 것은 저장 파일에 더한다."""
    model = cfg.get("model", "claude-haiku-5-5")
    out = [hyde_text(q, model) for q in questions]
    new = {q: t for q, t in zip(questions, out) if t != q and q not in load_store(model)}
    if new:
        save_store(model, {**load_store(model), **new})
        _stores[model] = load_store(model)
    return out
