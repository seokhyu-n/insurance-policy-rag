"""eval2 감수 결과를 반영해 평가셋 v1을 만들고 v1.1(= v1 + 특약 문항 r01~r20)로 합친다.

- audit.verdict가 "ok"인 문항만 남기고, 원래 순서를 유지한다.
- gold_pages는 수업 평가셋(무작위 100쪽만 사용)의 값을 쓰지 않고, 294쪽 전체에서
  근거의 2-gram 포함률이 0.7 이상인 쪽(단독으로 없으면 인접한 두 쪽을 이은 텍스트)으로 다시 계산한다.
- 질문이 특약을 지정하면(특약명 별칭 + '특약') rider를 채우고 gold_pages를 그 특약의 쪽으로 좁힌다.
  모호하거나 좁히면 비는 문항은 rider=None으로 두고 evalset/v1_rider_notes.md에 적는다 (사람이 판단).
- v1.1은 API를 부르지 않고 기존 eval_set_v1_1.json의 r-item(source=gen_rider)을 합친다.
  사람 검토로 뺀 문항(review_decisions.json)은 제외하고, gold_pages는 같은 특약 쪽 중 근거를 담은 쪽 모두로 넓힌다.

실행: python -m evalset.build_v1  (저장소 루트에서)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.rider import rider_candidates, rider_map  # noqa: E402
from rag.evaluate import bigram_coverage  # noqa: E402

EVAL_SET = ROOT / "eval2" / "eval_set.json"
ANALYSIS = ROOT / "eval2" / "analysis.json"
PAGES = ROOT / "baseline_pages.json"
OUT = ROOT / "evalset" / "eval_set_v1.json"
OUT_V11 = ROOT / "evalset" / "eval_set_v1_1.json"
DECISIONS = ROOT / "evalset" / "review_decisions.json"
NOTES = ROOT / "evalset" / "v1_rider_notes.md"
THRESHOLD = 0.7

def matching_pages(evidence: str, pages: dict[int, str]) -> list[int]:
    """근거를 담은 쪽: 단독 포함률 >= 0.7인 쪽, 없으면 인접 두 쪽을 이은 포함률 >= 0.7인 쌍의 두 쪽."""
    nums = sorted(pages)
    single = {p for p in nums if bigram_coverage(evidence, pages[p]) >= THRESHOLD}
    pair = set()
    for a, b in zip(nums, nums[1:]):
        if b != a + 1 or a in single or b in single:
            continue
        if bigram_coverage(evidence, pages[a] + "\n\n" + pages[b]) >= THRESHOLD:
            pair |= {a, b}
    return sorted(single | pair)


def build():
    items = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    audits = json.loads(ANALYSIS.read_text(encoding="utf-8"))
    verdicts = {a["id"]: a["audit"]["verdict"] for a in audits}
    pages = {p["page"]: p["text"] for p in json.loads(PAGES.read_text(encoding="utf-8"))}
    rmap = rider_map(ROOT / "policy.pdf")
    rider_names = sorted({v for v in rmap.values() if v})

    out, notes, changed, empty = [], [], [], []
    for it in items:
        if verdicts.get(it["id"]) != "ok":
            continue
        gold = matching_pages(it["evidence_quote"], pages)
        rider = None
        cands = rider_candidates(it["question"], rider_names)
        if cands:
            if len(cands) >= 2:
                notes.append((it["id"], f"질문이 특약 2개 이상({', '.join(cands)})을 가리킴"))
            elif "특약" not in it["question"]:
                notes.append((it["id"], f"'{cands[0]}' 관련 단어만 있고 '특약'을 직접 말하지 않음"))
            else:
                narrowed = [p for p in gold if rmap[p] == cands[0]]
                if narrowed:
                    rider, gold = cands[0], narrowed
                else:
                    notes.append((it["id"], f"{cands[0]} 쪽 안에 근거가 없음 (근거가 나온 쪽 {gold})"))
        elif "특약" in it["question"]:
            notes.append((it["id"], "'특약'이라고만 하고 특약명 별칭이 없음"))
        if not gold:
            empty.append(it["id"])
            gold = list(it["gold_pages"])  # 보고용으로 원래 값 유지
        if gold != it["gold_pages"]:
            changed.append((it["id"], it["gold_pages"], gold))
        out.append({
            "id": it["id"],
            "question": it["question"],
            "type": it["question_type"],
            "evidence_quote": it["evidence_quote"],
            "gold_pages": gold,
            "rider": rider,
            "source": "eval2",
        })

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    excluded = [it["id"] for it in items if verdicts.get(it["id"]) != "ok"]
    print(f"wrote {len(out)} items to {OUT}; excluded {excluded}")
    print(f"gold_pages 바뀐 문항 {len(changed)}개, 근거가 어느 쪽에서도 안 잡힌 문항 {empty}")
    for c in changed:
        print("  ", c)
    print("rider 지정:", {o['id']: o['rider'] for o in out if o["rider"]})

    lines = ["# v1 특약 지정 판단 메모", "",
             "`evalset/build_v1.py`가 규칙으로 정한 결과다. 아래 문항은 특약을 지정했는지 모호해서 rider=None으로 두었다.",
             "rider=None이면 같은 조항이 어느 쪽에 있든 정답으로 친다 (리더보드와 같은 규칙).", "",
             "| id | 이유 |", "|---|---|"]
    lines += [f"| {i} | {why} |" for i, why in notes] or ["| (없음) | |"]
    lines += ["", "근거가 어느 쪽에서도 잡히지 않은 문항: " + (", ".join(empty) or "없음"), ""]
    NOTES.write_text("\n".join(lines), encoding="utf-8")

    old = json.loads(OUT_V11.read_text(encoding="utf-8"))
    excluded_r = json.loads(DECISIONS.read_text(encoding="utf-8"))["exclude"]  # 사람 검토로 뺀 문항
    r_items = [it for it in old if it.get("source") == "gen_rider" and it["id"] not in excluded_r]
    # 특약 문항의 정답 쪽: 질문을 만든 한 쪽만이 아니라, 같은 특약 쪽 중 근거를 담은 쪽 모두 (v1과 같은 규칙)
    for it in r_items:
        rider_pages = {p: t for p, t in pages.items() if rmap.get(p) == it["rider"]}
        widened = sorted(set(matching_pages(it["evidence_quote"], rider_pages)) | set(it["gold_pages"]))
        if widened != it["gold_pages"]:
            print(f"  {it['id']} gold_pages {it['gold_pages']} -> {widened}")
            it["gold_pages"] = widened
    OUT_V11.write_text(json.dumps(out + r_items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(out) + len(r_items)} items to {OUT_V11} (v1 {len(out)} + 특약 {len(r_items)})")


if __name__ == "__main__":
    build()
