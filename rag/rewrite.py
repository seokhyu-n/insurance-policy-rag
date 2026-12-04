"""질문 다시 쓰기 (run07): 고객의 일상적인 질문을 약관 용어로 된 짧은 검색어로 바꾼다.

상황적용 질문은 길고 일상적인 말로 상황을 설명하지만 약관은 다른 표현을 쓴다
(예: "얼굴에 흉터가 크게 남았어요" ↔ "외모에 뚜렷한 추상을 남긴 때"). 1차 검색에만 다시 쓴 검색어를 쓰고,
리랭커는 원래 질문으로 채점한다 (rag.retrieve._rerank).

예시(few-shot)는 대회 질문이 아니라 약관 용어로 직접 만든 것이다. 결과는 rag.llm 캐시에 남아
같은 질문을 다시 바꿀 때 비용이 들지 않는다.

재현성: LLM은 같은 질문에도 매번 조금 다르게 답할 수 있고 cache/는 GitHub에 올리지 않는다.
그래서 바꾼 검색어를 data/rewrites/<model>.json에 저장해 커밋한다 (python -m rag.rewrite로 만든다).
rewrite_query는 이 파일을 먼저 읽으므로, 어느 PC에서든 API 없이 같은 제출 파일이 나온다.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rag import llm

SYSTEM = """당신은 치아보험 약관 검색을 돕습니다. 고객의 질문을 약관에서 근거 조항을 찾기 좋은 검색어로 바꾸세요.

# 규칙
- 질문의 쟁점을 약관에서 쓰는 용어로 바꾼다 (예: 이가 썩다 → 치아우식증, 신경치료 → 치수치료, 금니 → 크라운치료,
  보험료를 못 냈다 → 보험료 납입 연체·납입최고, 계약을 되살리다 → 부활(효력회복), 가입 때 말 안 한 병 → 계약 전 알릴 의무).
- 질문에 나온 특약 이름, 숫자, 기간, 병명은 그대로 둔다.
- 답을 추측해 넣지 않는다. 질문에 없는 조건을 더하지 않는다.
- 한 줄, 60자 이내의 명사구 위주 검색어로 쓴다.

# 예시
질문: 애가 넘어져서 앞니가 부러졌는데 씌우는 치료 받으면 보험금 나와요?
검색어: 재해로 인한 치아 파절 크라운치료 보험금 지급사유

질문: 보험료를 두 달 못 냈더니 해지됐다는데 다시 살릴 수 있나요?
검색어: 보험료 납입 연체로 해지된 계약의 부활(효력회복) 청약

질문: 가입할 때 치과 다닌 걸 깜빡하고 말 안 했어요. 문제 되나요?
검색어: 계약 전 알릴 의무 위반의 효과 계약 해지 보장 제한"""

SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}


STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "rewrites"


def _prompt_id() -> str:
    """프롬프트(SYSTEM)가 바뀌면 저장된 검색어를 쓰지 않도록 프롬프트 해시를 함께 기록한다."""
    return hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:12]


def _store_path(model: str) -> Path:
    return STORE_DIR / f"{model}.json"


def load_store(model: str) -> dict[str, str]:
    """GitHub에 올린 '바꾼 검색어' 파일. 프롬프트가 같을 때만 쓴다 (재현성: 어느 PC에서든 API 없이 같은 결과)."""
    p = _store_path(model)
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["queries"] if d.get("prompt_id") == _prompt_id() and d.get("model") == model else {}


def save_store(model: str, queries: dict[str, str]) -> Path:
    p = _store_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model, "prompt_id": _prompt_id(), "queries": dict(sorted(queries.items()))}
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return p


_stores: dict[str, dict[str, str]] = {}


def rewrite_query(question: str, model: str = "claude-haiku-5-5") -> str:
    """질문 하나를 검색어로 바꾼다. 저장 파일(data/rewrites/<model>.json)에 있으면 그것을 쓰고(API 호출 없음),
    없으면 LLM을 부른다. 실패하면(응답 잘림·API 오류) 원래 질문을 그대로 쓴다."""
    if model not in _stores:
        _stores[model] = load_store(model)
    if question in _stores[model]:
        return _stores[model][question]
    try:
        res = llm.call(model, SYSTEM, f"질문: {question}", schema=SCHEMA, max_tokens=256)
    except RuntimeError:
        return question
    q = (res.get("json") or {}).get("query", "").strip()
    return q or question


def first_stage_queries(questions: list[str], cfg: dict | None) -> list[str]:
    """retriever.rewrite 설정대로 1차 검색에 쓸 질문을 만든다.
    mode "replace": 다시 쓴 검색어만, "append": 원래 질문 + 다시 쓴 검색어. 설정이 없으면 원래 질문 그대로.

    skip_pattern (run08): 질문에 이 정규식이 걸리면 mode 대신 skip_as를 쓴다.
    장해분류표 질문("지급률이 몇 퍼센트")은 질문의 표현이 이미 표의 낱말과 가까워서, 다시 쓰면 오히려
    빗나갈 수 있다(run07a에서 분류표 0.920 → 0.850). skip_as "original": 원래 질문만(기본), "append": 원래 + 바꾼 검색어."""
    import re

    if not cfg:
        return list(questions)
    model, mode = cfg.get("model", "claude-haiku-5-5"), cfg.get("mode", "append")
    skip, skip_as = cfg.get("skip_pattern"), cfg.get("skip_as", "original")
    if mode not in ("replace", "append"):
        raise ValueError(f"알 수 없는 rewrite mode {mode!r} (replace 또는 append)")
    if skip_as not in ("original", "append"):
        raise ValueError(f"알 수 없는 skip_as {skip_as!r} (original 또는 append)")
    out = []
    for q in questions:
        m = "skip" if skip and re.search(skip, q) else mode
        if m == "skip" and skip_as == "original":
            out.append(q)
            continue
        r = rewrite_query(q, model)
        out.append(r if m == "replace" else f"{q} {r}")
    return out


def main() -> None:
    """대회 질문과 평가셋 질문의 바꾼 검색어를 data/rewrites/<model>.json으로 저장한다 (캐시가 있으면 비용 0)."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--eval", default="evalset/eval_set_v2.json")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    template = json.loads((root / "submission_template.json").read_text(encoding="utf-8"))["results"]
    questions = [it["question"] for it in template]
    questions += [it["question"] for it in json.loads((root / args.eval).read_text(encoding="utf-8"))]
    _stores[args.model] = {}  # 저장 파일이 아니라 LLM(캐시)에서 새로 읽는다
    queries = {q: rewrite_query(q, args.model) for q in dict.fromkeys(questions)}
    p = save_store(args.model, queries)
    same = sum(1 for q, r in queries.items() if r == q)
    print(f"저장: {p} ({len(queries)}문항, 원래 질문 그대로인 것 {same}개)")


if __name__ == "__main__":
    main()
