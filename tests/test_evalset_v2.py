import json
from pathlib import Path

import pytest

from rag.evaluate import bigram_coverage, normalize
from tests.needs import needs

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "evalset" / "eval_set_v2.json"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


@needs("evalset/eval_set_v1_1.json", "evalset/eval_set_v2.json")
def test_v2_is_v1_1_plus_new_items_minus_reviewed_exclusions():
    v11, v2 = load(ROOT / "evalset" / "eval_set_v1_1.json"), load(V2)
    excluded = set(load(ROOT / "evalset" / "review_decisions.json")["exclude"])
    new = v2[len(v11):]
    assert v2[:len(v11)] == v11
    # 생성 50문항(v01~v50) 중 사람 검토로 뺀 9문항을 제외한 41문항, id는 다시 매기지 않음
    assert [it["id"] for it in new] == [f"v{i:02d}" for i in range(1, 51) if f"v{i:02d}" not in excluded]
    assert len(new) == 41 and len(v2) == 95
    assert len({it["id"] for it in v2}) == len(v2)
    counts = {}
    for it in new:
        counts[it["type"]] = counts.get(it["type"], 0) + 1
        assert set(it) == {"id", "question", "type", "evidence_quote", "gold_pages", "rider", "source"}
    assert counts == {"분류표": 10, "수치기간": 7, "정의": 6, "일상표현": 11, "조건예외": 7}
    assert sum(1 for it in new if it["rider"]) == 11


@needs("evalset/eval_set_v2.json", "baseline_pages.json")
def test_v2_new_items_evidence_verbatim_and_rider_rules():
    pages = {p["page"]: p["text"] for p in load(ROOT / "baseline_pages.json")}
    for it in load(V2)[54:]:
        assert any(normalize(it["evidence_quote"]) in normalize(pages[p]) for p in it["gold_pages"]), it["id"]
        if it["rider"]:
            assert it["rider"] in it["question"], it["id"]
        else:
            assert "특약" not in it["question"], it["id"]


@pytest.mark.skipif(not (ROOT / "policy.pdf").exists(), reason="policy.pdf 없음")
def test_v2_new_items_gold_pages_complete():
    from rag.rider import rider_map

    rmap = rider_map(ROOT / "policy.pdf")
    pages = {p["page"]: p["text"] for p in load(ROOT / "baseline_pages.json")}
    for it in load(V2)[54:]:
        scope = {p: t for p, t in pages.items() if rmap.get(p) == it["rider"]} if it["rider"] else pages
        full = {p for p, t in scope.items() if bigram_coverage(it["evidence_quote"], t) >= 0.7}
        assert full <= set(it["gold_pages"]), (it["id"], sorted(full - set(it["gold_pages"])))
        if it["rider"]:
            assert all(rmap[p] == it["rider"] for p in it["gold_pages"]), it["id"]
