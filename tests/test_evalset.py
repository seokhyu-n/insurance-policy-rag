import json
from pathlib import Path

import pytest

from evalset.gen_rider import rider_map
from rag.evaluate import bigram_coverage
from tests.needs import needs

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


@needs("evalset/eval_set_v1.json")
def test_v1_excludes_bad_audit():
    items = load("evalset/eval_set_v1.json")
    ids = {it["id"] for it in items}
    assert len(items) == 35
    assert not ids & {"e02", "e05", "e07", "e08", "e35"}


@needs("evalset/eval_set_v1.json")
def test_v1_fields_complete():
    for it in load("evalset/eval_set_v1.json"):
        assert it["evidence_quote"].strip() and it["gold_pages"]
        assert set(it) == {"id", "question", "type", "evidence_quote", "gold_pages", "rider", "source"}


@needs("evalset/eval_set_v1.json", "baseline_pages.json")
def test_v1_gold_pages_cover_all_matching_pages_when_no_rider():
    pages = {p["page"]: p["text"] for p in load("baseline_pages.json")}
    for it in load("evalset/eval_set_v1.json"):
        if it["rider"] is None:
            full = {pg for pg, t in pages.items() if bigram_coverage(it["evidence_quote"], t) >= 0.7}
            assert full <= set(it["gold_pages"]), (it["id"], sorted(full - set(it["gold_pages"])))


@pytest.mark.skipif(not (ROOT / "policy.pdf").exists(), reason="policy.pdf 없음")
def test_rider_items_gold_pages_are_that_riders_pages():
    rmap = rider_map(ROOT / "policy.pdf")
    n = 0
    for name in ("eval_set_v1", "eval_set_v1_1"):
        for it in load(f"evalset/{name}.json"):
            if it["rider"]:
                n += 1
                assert it["rider"] in set(rmap.values())
                assert all(rmap[p] == it["rider"] for p in it["gold_pages"]), it["id"]
    assert n >= 20


@pytest.mark.skipif(not (ROOT / "policy.pdf").exists(), reason="policy.pdf 없음")
def test_rider_items_gold_pages_cover_all_matching_rider_pages():
    # 특약 문항은 그 특약 쪽 중 근거 포함률 0.7 이상인 쪽이 모두 정답 쪽에 있어야 한다
    rmap = rider_map(ROOT / "policy.pdf")
    pages = {p["page"]: p["text"] for p in load("baseline_pages.json")}
    for it in load("evalset/eval_set_v1_1.json"):
        if it["rider"]:
            full = {pg for pg, t in pages.items() if rmap.get(pg) == it["rider"] and bigram_coverage(it["evidence_quote"], t) >= 0.7}
            assert full <= set(it["gold_pages"]), (it["id"], sorted(full - set(it["gold_pages"])))


@needs("evalset/eval_set_v1.json", "evalset/eval_set_v1_1.json")
def test_v1_1_is_v1_plus_rider_items():
    v1, v11 = load("evalset/eval_set_v1.json"), load("evalset/eval_set_v1_1.json")
    excluded = {i for i in load("evalset/review_decisions.json")["exclude"] if i.startswith("r")}
    assert excluded == {"r04"}
    expected = [f"r{i:02d}" for i in range(1, 21) if f"r{i:02d}" not in excluded]
    assert v11[:len(v1)] == v1 and [it["id"] for it in v11[len(v1):]] == expected
