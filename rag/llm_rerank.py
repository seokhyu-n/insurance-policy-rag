"""LLM 리랭킹 (run12): bge 리랭커 상위 후보를 Claude가 한 번 더 순서 매긴다.

질문과 후보 문단(검색용 search_text, [특약명] 머리말 포함)을 보여 주고 근거가 되는 순서대로 번호(최대 5개)를 받는다.
LLM은 순서만 정하고 문단을 만들지 않는다. 결과 = LLM이 고른 것 + 나머지 후보(원래 순서).
실패(API 오류·응답 잘림·거절로 JSON 없음)하면 원래(bge) 순서를 그대로 쓴다.

재현성: LLM은 같은 입력에도 조금씩 다르게 답할 수 있고 cache/는 커밋하지 않으므로,
결과를 data/llm_rerank/<model>.json에 저장해 커밋한다(rag.rewrite와 같은 방식). 저장 파일에 있으면 API를 부르지 않는다.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag import llm

SYSTEM = """당신은 보험 약관(치아보험) 검색 결과를 평가합니다. 고객 질문과 약관 문단 후보들이 주어집니다.
질문에 답하는 근거 조항이 들어 있는 문단을 관련이 큰 순서대로 고르세요.

# 규칙
- 질문에 대한 답(조건, 금액, 기간, 절차 등)을 직접 담고 있는 문단을 가장 앞에 둔다. 주제만 비슷하고 답이 없는 문단은 뒤로.
- 질문이 특정 특약을 지정하면 그 특약의 문단(앞의 [특약명] 표시)이 정답이다. 다른 특약이나 보통약관의 비슷한 조항은 뒤로.
- 질문이 특약을 지정하지 않으면 보통약관(머리말 없음)의 조항을 우선한다.
- 후보 번호만 쓰고, 최대 5개, 중복 없이."""

SCHEMA = {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}
MAX_TOKENS = 8000  # Opus 5.5는 생각(thinking)이 항상 켜져 있어 넉넉히
WORKERS = 4
STORE_DIR = Path(__file__).resolve().parent.parent / "data" / "llm_rerank"
_stores: dict[str, dict[str, list[str]]] = {}


def _prompt_id() -> str:
    return hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest()[:12]


def _key(question: str, cands: list[dict]) -> str:
    raw = question + "\n" + ",".join(c["chunk_id"] for c in cands)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _store_path(model: str) -> Path:
    return STORE_DIR / f"{model}.json"


def load_store(model: str) -> dict[str, list[str]]:
    """커밋한 결과 파일. 프롬프트·모델이 같을 때만 쓴다."""
    p = _store_path(model)
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["rankings"] if d.get("prompt_id") == _prompt_id() and d.get("model") == model else {}


def save_store(model: str, rankings: dict[str, list[str]]) -> Path:
    p = _store_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"model": model, "prompt_id": _prompt_id(), "rankings": dict(sorted(rankings.items()))}
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return p


def _ask(question: str, cands: list[dict], model: str, effort: str | None = None) -> list[str] | None:
    """LLM이 고른 chunk_id 순서. 실패하면 None."""
    user = f"질문: {question}\n\n" + "\n\n".join(f"[{i}] {c.get('search_text', c['text'])}" for i, c in enumerate(cands))
    try:
        # effort를 올리면 생각이 길어져 응답이 잘릴 수 있으므로 한도를 늘린다(잘리면 bge 순서로 돌아감)
        kw = {"effort": effort} if effort else {}
        res = llm.call(model, SYSTEM, user, schema=SCHEMA, max_tokens=MAX_TOKENS * 2 if effort else MAX_TOKENS, **kw)
        ranking = (res.get("json") or {})["ranking"]
    except (RuntimeError, ValueError, KeyError, TypeError):
        return None
    picked = [i for i in dict.fromkeys(ranking) if isinstance(i, int) and 0 <= i < len(cands)][:5]
    return [cands[i]["chunk_id"] for i in picked]


def _apply(cands: list[dict], ids: list[str] | None) -> list[dict]:
    if not ids:
        return list(cands)
    by_id = {c["chunk_id"]: c for c in cands}
    first = [by_id[i] for i in ids if i in by_id]
    return first + [c for c in cands if c["chunk_id"] not in ids]


def merge_rrf(llm_order: list[dict], base_order: list[dict], k: int = 60) -> list[dict]:
    """run12b: LLM 순서와 원래(bge) 순서를 같은 비중의 RRF로 합친다. LLM이 bge 상위의 정답을
    5위 밖으로 밀어내는 것(run12a의 v47)을 막는다. 동점은 원래 순서가 먼저."""
    lr = {c["chunk_id"]: i for i, c in enumerate(llm_order)}
    br = {c["chunk_id"]: i for i, c in enumerate(base_order)}
    score = lambda c: 1 / (k + 1 + lr[c["chunk_id"]]) + 1 / (k + 1 + br[c["chunk_id"]])
    return sorted(base_order, key=lambda c: (-score(c), br[c["chunk_id"]]))


def keep_top(llm_order: list[dict], base_order: list[dict], n: int) -> list[dict]:
    """run12d: LLM 순서의 앞 n개만 지키고 나머지 자리는 원래(bge) 순서로 채운다.
    LLM의 1위 판단(리더보드에서 효과가 큼)은 그대로 두면서, LLM이 뺀 bge 상위 정답(run12a의 v47)을 Top-k에 되살린다."""
    top = llm_order[:n]
    ids = {c["chunk_id"] for c in top}
    return top + [c for c in base_order if c["chunk_id"] not in ids]


def rerank_one(question: str, cands: list[dict], model: str) -> list[dict]:
    """후보 전체를 LLM에 보여 주고 다시 정렬한다 (저장 파일은 쓰지 않음)."""
    return _apply(cands, _ask(question, cands, model))


def rerank_all(questions: list[str], pools: list[list[dict]], cfg: dict, tops: list[int] | None = None) -> list[list[dict]]:
    """질문마다 앞의 cfg["top"]개만 LLM에 보여 주고, 결과 = LLM 순서 + 나머지(원래 순서).
    tops를 주면 질문마다 보여 줄 개수가 다르다(run24 inject). 저장 파일에 있으면 그것을 쓰고, 새로 부른 결과는 저장 파일에 더한다."""
    model, top, effort = cfg["model"], cfg.get("top", 10), cfg.get("effort")
    if tops is None:
        tops = [top] * len(questions)
    name = f"{model}-effort-{effort}" if effort else model  # effort(생각 깊이)가 다르면 결과를 다른 파일에 저장
    if name not in _stores:
        _stores[name] = load_store(name)
    store = _stores[name]
    jobs = [(i, q, pool[:t]) for i, (q, pool, t) in enumerate(zip(questions, pools, tops))]
    permute = cfg.get("permute")
    if permute not in (None, "reverse"):
        raise ValueError(f"알 수 없는 permute {permute!r} (reverse만 가능)")
    # 물어볼 목록: 원래 순서, permute=reverse면 거꾸로 된 순서도 (키가 달라 같은 저장 파일에 함께 저장)
    asks = [(q, c) for _, q, c in jobs] + ([(q, c[::-1]) for _, q, c in jobs] if permute else [])
    missing = [(q, c) for q, c in asks if _key(q, c) not in store]
    if missing:
        with ThreadPoolExecutor(WORKERS) as ex:
            answers = list(ex.map(lambda j: _ask(j[0], j[1], model, effort), missing))
        new = {_key(q, c): ids for (q, c), ids in zip(missing, answers) if ids}
        if new:
            store.update(new)
            if cfg.get("save", True):  # 챗봇(12/2)은 save=False: 챗봇 질문을 대회 재현용 저장 파일에 쓰지 않는다
                save_store(name, store)
    out = []
    for (i, q, c), pool in zip(jobs, pools):
        order = _apply(c, store.get(_key(q, c)))
        if permute:
            # run17: LLM은 앞에 보인 후보를 고르는 경향(위치 편향)이 있을 수 있어, 거꾸로 보여 준 결과와 RRF로 합친다
            order2 = _apply(c, store.get(_key(q, c[::-1])))  # 고르지 않은 나머지는 원래(bge) 순서
            r1 = {x["chunk_id"]: n for n, x in enumerate(order)}
            r2 = {x["chunk_id"]: n for n, x in enumerate(order2)}
            rb = {x["chunk_id"]: n for n, x in enumerate(c)}  # 동점이면 원래(bge) 순서
            order = sorted(c, key=lambda x: (-(1 / (61 + r1[x["chunk_id"]]) + 1 / (61 + r2[x["chunk_id"]])), rb[x["chunk_id"]]))
        out.append(order + pool[len(c):])
    return out
