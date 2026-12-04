"""특약 지정 문항 20개 생성 (평가셋 v1.1).

실행: python -m evalset.gen_rider  (저장소 루트에서)
"""
import json
import random
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import llm  # noqa: E402
from rag.evaluate import normalize  # noqa: E402
from rag.rider import rider_map  # noqa: E402,F401  (쪽→특약 사전, 다른 모듈도 여기서 가져다 씀)

MODEL = "claude-sonnet-5-5"
SEED = 42

# 쪽 바닥글: "<특약명>(무배당, 갱신형) 165"
_FOOTER = re.compile(r"([^\s()]*특약[^\s()]*)\s*\(무배당[^)]*\)\s*\d+")


def rider_of_page(text: str) -> str | None:
    """쪽 바닥글에서 특약명을 읽는다. 보통약관 바닥글이면 None.
    (바닥글은 쪽의 일부만 잡히므로 후보 선정에는 rider_map을 쓴다.)"""
    m = _FOOTER.search(text)
    return m.group(1) if m else None


SYSTEM = (
    "당신은 보험 약관 기반 질의응답 평가셋을 만드는 도우미입니다. "
    "주어진 약관 쪽 텍스트만 보고, 그 쪽에 답이 있는 질문 1개와 근거 문장을 만드세요.\n"
    "규칙:\n"
    "- question: 보험 가입자(고객)가 상담원에게 묻는 자연스러운 구어체 한국어. 반드시 특약명을 그대로 포함. "
    "근거 문장을 그대로 베끼지 말고 일상 표현으로 바꿔 물을 것.\n"
    "- 질문은 정확히 하나의 쟁점만 묻는다. '그리고', '또', '~는요?' 처럼 두 가지 이상을 묻지 말 것.\n"
    "- 질문의 답이 evidence_quote 안에 완전히 들어 있어야 한다. "
    "질문에 나온 모든 내용(예: 병명, 기간, 금액)에 대한 답이 evidence_quote에 직접 있어야 하며, "
    "근거에 없는 내용은 묻지 말 것.\n"
    "- evidence_quote: 질문의 답이 되는 문장을 쪽 텍스트에서 글자 그대로 복사(수정·요약 금지, 1~3문장). "
    "'다음 각 호' 같은 도입부만 복사하지 말고 답이 되는 내용까지 포함할 것.\n"
    "- 특약명이 아니라 이 특약에만 해당하는 내용(그 특약의 고유 조건, 보장, 절차)을 묻는 것이 좋다. "
    "민법·상법 조문을 그대로 옮긴 일반 규정은 피할 것."
)
SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "evidence_quote": {"type": "string"}},
    "required": ["question", "evidence_quote"],
    "additionalProperties": False,
}


def unique_to_rider(evidence: str, rider: str, rmap: dict, norm_pages: dict[int, str]) -> bool:
    """정규화한 근거가 해당 특약 쪽 범위 밖의 어떤 쪽에도 들어 있지 않으면 True."""
    ev = normalize(evidence)
    return not any(ev in txt for pg, txt in norm_pages.items() if rmap[pg] != rider)


def candidates(pages: dict[int, str], rmap: dict[int, str | None]) -> list[tuple[int, str]]:
    """특약 쪽 중 본문 300자 이상인 쪽을 seed 42로 섞고, 특약마다 최대 3쪽씩 고른 순서."""
    pool = [p for p, r in rmap.items() if r and len(normalize(pages[p])) >= 300]
    random.Random(SEED).shuffle(pool)
    per: dict[str, int] = {}
    out, rest = [], []
    for p in pool:
        r = rmap[p]
        if per.get(r, 0) >= 3:
            rest.append((p, r))  # 상한을 넘는 쪽은 후보가 모자랄 때만 뒤에서 쓴다
            continue
        per[r] = per.get(r, 0) + 1
        out.append((p, r))
    return out + rest


def main(n: int = 20):
    pages = {p["page"]: p["text"] for p in json.loads((ROOT / "baseline_pages.json").read_text(encoding="utf-8"))}
    rmap = rider_map(ROOT / "policy.pdf")
    norm_pages = {p: normalize(t) for p, t in pages.items()}
    items, total, discarded = [], 0.0, []
    for page, rider in candidates(pages, rmap):
        if len(items) >= n:
            break
        user = f"특약명: {rider}\n\n[약관 쪽 텍스트]\n{pages[page]}"
        res = llm.call(MODEL, SYSTEM, user, schema=SCHEMA, max_tokens=1024)
        total += res["cost_usd"]
        q, ev = res["json"]["question"].strip(), res["json"]["evidence_quote"].strip()
        if not ev or normalize(ev) not in normalize(pages[page]):
            discarded.append((page, rider, "근거가 원문에 없음"))
            continue
        if "\ufffd" in ev:
            discarded.append((page, rider, "근거에 깨진 글자(U+FFFD)"))
            continue
        if not unique_to_rider(ev, rider, rmap, norm_pages):
            discarded.append((page, rider, "다른 쪽(보통약관 등)에도 같은 근거가 있음"))
            continue
        if rider not in q:
            discarded.append((page, rider, "질문에 특약명 없음"))
            continue
        items.append({"id": f"r{len(items) + 1:02d}", "question": q, "type": "특약지정",
                      "evidence_quote": ev, "gold_pages": [page], "rider": rider, "source": "gen_rider"})
    v1 = json.loads((ROOT / "evalset" / "eval_set_v1.json").read_text(encoding="utf-8"))
    out = ROOT / "evalset" / "eval_set_v1_1.json"
    out.write_text(json.dumps(v1 + items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"생성 {len(items)}문항, 버림 {len(discarded)}: {discarded}, 비용 ${total:.4f} (캐시 적중분 제외)")


if __name__ == "__main__":
    main()
