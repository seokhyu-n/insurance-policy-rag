"""평가셋 v2: v1.1(54문항)에 유형을 고르게 담은 50문항을 더한다.

v1.1은 54문항이라 Hit@5가 0.963(52/54)까지 차서 후보끼리 구분이 어려워졌다(run05).
대회 질문 유형(강의자료 p.57: 일상 표현, 특약 지정, 숫자·기간, 조건·예외, 분류표) 중 부족한 것을 채운다.

- 유형별 문항 수(SLOTS): 분류표 10, 수치기간 10, 정의 8, 일상표현 12, 조건예외 10. 그중 14문항은 특약 지정
  (대회 질문의 약 27%가 특약을 언급).
- 질문 생성: claude-sonnet-5-5가 약관 쪽 텍스트 하나만 보고 질문 1개와 근거 문장(원문 그대로)을 만든다.
  대회 질문은 쓰지 않는다. 결과는 rag/llm.py 캐시에 남는다.
- 검증(코드): 근거가 원문에 그대로 있음, 깨진 글자 없음, 특약 지정 문항은 질문에 특약명이 있고
  rag.rider.detect_rider가 그 특약을 찾음, 특약 미지정 문항은 질문이 특약을 지정하지 않음.
- 정답 쪽: 특약 지정 문항은 그 특약 쪽 중 근거 포함률 0.7 이상인 쪽 모두, 미지정 문항은 294쪽 전체에서 모두
  (v1과 같은 규칙, evalset.build_v1.matching_pages). v1.1 특약 문항과 달리 "근거가 그 특약에만 있다"는
  조건은 두지 않는다. 여러 특약에 같은 조항이 있는데 특약을 지정해 묻는 경우가 대회에서 가장 어려운 경우라 포함한다.
- 이미 v1.1의 정답 쪽인 쪽은 다시 고르지 않는다(다양성).
- 생성 50문항 중 사람 검토로 뺀 문항(review_decisions.json, 9문항)은 v2에 넣지 않는다. id는 다시 매기지 않는다.
- 다음에 문항을 새로 만들 때는 근거가 조 제목 목록인 경우, 근거가 조건·사유만 있고 결론이 없는 경우를
  자동으로 거르는 검사를 추가한다 (지금 넣으면 같은 캐시로 다시 만들 때 문항 구성이 바뀌어 검토 결과와 어긋난다).

실행: venv\\Scripts\\python.exe -m evalset.gen_v2  (저장소 루트에서, policy.pdf 필요, API 비용 약 $0.5 이하)
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalset.build_v1 import matching_pages  # noqa: E402
from rag import llm  # noqa: E402
from rag.evaluate import normalize  # noqa: E402
from rag.rider import detect_rider, rider_map  # noqa: E402

MODEL = "claude-sonnet-5-5"
SEED = 42
V11 = ROOT / "evalset" / "eval_set_v1_1.json"
DECISIONS = ROOT / "evalset" / "review_decisions.json"
OUT = ROOT / "evalset" / "eval_set_v2.json"
REVIEW = ROOT / "evalset" / "review_v2.md"

# (유형, 특약 지정 문항 수, 미지정 문항 수)
SLOTS = [("분류표", 0, 10), ("수치기간", 4, 6), ("정의", 3, 5), ("일상표현", 4, 8), ("조건예외", 3, 7)]

TYPE_RULES = {
    "분류표": "약관의 분류표(장해분류표, 질병·치아 분류, 코드표 등)에서 특정 항목의 분류·코드·지급률·등급 중 하나를 묻는다.",
    "수치기간": "기간·일수·횟수·금액·비율 같은 숫자 하나를 묻는다 (예: 며칠 안에, 몇 %, 몇 년).",
    "정의": "약관에 정의된 용어 하나의 뜻을 묻는다. 용어를 그대로 쓰지 말고 고객이 아는 말로 바꿔 물어도 좋다.",
    "일상표현": "약관 용어를 거의 쓰지 않고, 고객이 실제 상황을 설명하듯 아주 일상적인 말로 묻는다 "
               "(예: '은행에서 보험료를 냈는데 영수증을 못 받았어요').",
    "조건예외": "보장되는지·안 되는지, 예외에 해당하는지처럼 조건이나 예외 하나를 묻는다.",
}

SYSTEM = (
    "당신은 보험 약관 기반 질의응답 평가셋을 만드는 도우미입니다. "
    "주어진 약관 쪽 텍스트만 보고, 그 쪽에 답이 있는 질문 1개와 근거 문장을 만드세요.\n"
    "규칙:\n"
    "- question: 보험 가입자(고객)가 상담원에게 묻는 자연스러운 구어체 한국어. "
    "근거 문장을 그대로 베끼지 말고 일상 표현으로 바꿔 물을 것.\n"
    "- 질문은 정확히 하나의 쟁점만 묻는다. '그리고', '또', '~는요?' 처럼 두 가지 이상을 묻지 말 것.\n"
    "- 질문의 답이 evidence_quote 안에 완전히 들어 있어야 한다. 근거에 없는 내용은 묻지 말 것.\n"
    "- evidence_quote: 질문의 답이 되는 문장(또는 표의 한 행)을 쪽 텍스트에서 글자 그대로 복사"
    "(수정·요약 금지, 1~3문장, 40자 이상). '다음 각 호' 같은 도입부만 복사하지 말고 답이 되는 내용까지 포함할 것.\n"
    "- 사용자 메시지의 '질문 유형'과 '특약 지정' 지시를 반드시 따를 것."
)
SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "evidence_quote": {"type": "string"}},
    "required": ["question", "evidence_quote"],
    "additionalProperties": False,
}

_CODE = re.compile(r"[A-Z]\d{2}")


def page_pools(pages: dict[int, str], rmap: dict[int, str | None], used: set[int]) -> dict[str, list[int]]:
    """쪽 후보: 'table' 분류표가 있는 별첨 쪽, 'main' 보통약관 본문 쪽, 'rider' 특약 쪽. seed 42로 섞는다."""
    def is_toc(t: str) -> bool:  # \ubaa9\ucc28 \ucabd: \ud45c \uc548\uc5d0 '\uc81cn\uc870'\uac00 \uc794\ub729 \uc788\ub2e4
        return "|" in t and len(re.findall(r"\uc81c\d+\uc870", t)) >= 8

    usable = {p for p, t in pages.items() if len(normalize(t)) >= 300 and "\ufffd" not in t[:50] and not is_toc(t)}
    ok = usable - used
    first_rider = min(p for p, r in rmap.items() if r)
    last_rider = max(p for p, r in rmap.items() if r)
    pools = {
        # \ubd84\ub958\ud45c \ucabd\uc740 \uc218\uac00 \uc801\uc5b4\uc11c v1.1 \uc815\ub2f5 \ucabd\uc774\uc5b4\ub3c4 \ub2e4\uc2dc \uc4f4\ub2e4 (\uac19\uc740 \ucabd\uc758 \ub2e4\ub978 \ud56d\ubaa9\uc744 \ubb3b\uac8c \ub428)
        "table": [p for p in usable if p > last_rider and rmap[p] is None and ("|" in pages[p] or _CODE.search(pages[p]))],
        "main": [p for p in ok if p < first_rider and rmap[p] is None],
        "rider": [p for p in ok if rmap[p]],
    }
    for i, k in enumerate(sorted(pools)):
        random.Random(SEED + i).shuffle(pools[k])
    return pools


def user_message(qtype: str, rider: str | None, text: str) -> str:
    teuk = (f"특약 지정: 이 질문은 '{rider}'를 지정한다. 질문에 특약명 '{rider}'를 그대로 넣을 것."
            if rider else "특약 지정: 하지 않는다. 질문에 특약 이름이나 '특약'이라는 말을 넣지 말 것.")
    return f"질문 유형: {qtype} — {TYPE_RULES[qtype]}\n{teuk}\n\n[약관 쪽 텍스트]\n{text}"


def check(q: str, ev: str, page_text: str, rider: str | None, rider_names: list[str]) -> str | None:
    """문제가 있으면 이유, 없으면 None."""
    if len(normalize(ev)) < 20:
        return "근거가 너무 짧음"
    if normalize(ev) not in normalize(page_text):
        return "근거가 원문에 없음"
    if "\ufffd" in ev:
        return "근거에 깨진 글자"
    found = detect_rider(q, rider_names)
    if rider and (rider not in q or found != rider):
        return "특약 지정 질문인데 특약을 찾지 못함"
    if not rider and (found or "특약" in q):
        return "특약 미지정이어야 하는데 특약을 언급"
    return None


def main() -> None:
    pages = {p["page"]: p["text"] for p in json.loads((ROOT / "baseline_pages.json").read_text(encoding="utf-8"))}
    rmap = rider_map(ROOT / "policy.pdf")
    rider_names = sorted({r for r in rmap.values() if r})
    v11 = json.loads(V11.read_text(encoding="utf-8"))
    used = {p for it in v11 for p in it["gold_pages"]}
    pools = page_pools(pages, rmap, used)
    rider_cycle = [r for r in rider_names]  # 특약을 돌아가며 고른다
    random.Random(SEED).shuffle(rider_cycle)

    items, discarded, total = [], [], 0.0
    taken: set[int] = set()
    ri = 0
    for qtype, n_rider, n_main in SLOTS:
        for want_rider in [True] * n_rider + [False] * n_main:
            made = False
            for _ in range(8):  # 한 칸에 최대 8쪽까지 시도
                if want_rider:
                    rider = rider_cycle[ri % len(rider_cycle)]
                    ri += 1
                    cand = [p for p in pools["rider"] if rmap[p] == rider and p not in taken]
                else:
                    rider = None
                    cand = [p for p in pools["table" if qtype == "분류표" else "main"] if p not in taken]
                if not cand:
                    continue
                page = cand[0]
                taken.add(page)
                try:
                    res = llm.call(MODEL, SYSTEM, user_message(qtype, rider, pages[page]), schema=SCHEMA, max_tokens=2048)
                except RuntimeError as e:  # 응답 잘림·API 실패: 이 쪽은 버리고 다음 쪽으로
                    discarded.append((qtype, page, rider, str(e)[:40]))
                    continue
                total += res["cost_usd"]
                q, ev = res["json"]["question"].strip(), res["json"]["evidence_quote"].strip()
                why = check(q, ev, pages[page], rider, rider_names)
                if why:
                    discarded.append((qtype, page, rider, why))
                    continue
                scope = {p: t for p, t in pages.items() if rmap.get(p) == rider} if rider else pages
                gold = sorted(set(matching_pages(ev, scope)) | {page})
                items.append({"id": f"v{len(items) + 1:02d}", "question": q, "type": qtype, "evidence_quote": ev,
                              "gold_pages": gold, "rider": rider, "source": "gen_v2"})
                made = True
                break
            if not made:
                discarded.append((qtype, None, None, "칸을 채우지 못함"))

    excluded = json.loads(DECISIONS.read_text(encoding="utf-8"))["exclude"]  # 사람 검토로 뺀 문항 (id는 그대로 둔다)
    kept = [it for it in items if it["id"] not in excluded]
    OUT.write_text(json.dumps(v11 + kept, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"사람 검토로 제외 {len(items) - len(kept)}문항 → v2 = v1.1 {len(v11)} + 새 {len(kept)} = {len(v11) + len(kept)}문항")
    sample = random.Random(SEED).sample(items, min(10, len(items)))
    lines = ["# 평가셋 v2 추가 문항 검토 (표본 10문항, seed 42)", "",
             "| id | 유형 | 특약 | 질문 | 근거(evidence_quote) | 정답 쪽 | 판정 |", "|---|---|---|---|---|---|---|"]
    for it in sorted(sample, key=lambda x: x["id"]):
        cell = lambda s: s.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {it['id']} | {it['type']} | {it['rider'] or '-'} | {cell(it['question'])} | "
                     f"{cell(it['evidence_quote'])} | {it['gold_pages']} | "
                     f"{'제외: ' + excluded[it['id']] if it['id'] in excluded else 'OK'} |")
    others = sorted(i for i in excluded if i.startswith("v") and i not in {s["id"] for s in sample})
    lines += ["", "검토: 2026-11-30 사용자. 표본 10문항을 본 뒤 나머지 40문항도 같은 기준"
              "(고객이 할 질문인가, 근거에 답이 있는가, 근거가 본문인가)으로 검토했다.",
              f"표본 밖에서 제외한 문항: {', '.join(others)}. 이유는 `evalset/review_decisions.json`."]
    REVIEW.write_text("\n".join(lines) + "\n", encoding="utf-8")
    by_type = {}
    for it in items:
        by_type[it["type"]] = by_type.get(it["type"], 0) + 1
    print(f"생성 {len(items)}문항 {by_type}, 특약 지정 {sum(1 for it in items if it['rider'])}, "
          f"버림 {len(discarded)}, 비용 ${total:.4f} (캐시 적중분 제외)")
    for d in discarded:
        print("  버림:", d)


if __name__ == "__main__":
    main()
