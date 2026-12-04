import json
from pathlib import Path

import pytest

from evalset.gen_rider import rider_map, rider_of_page
from rag.evaluate import normalize
from tests.needs import needs

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_rider_of_page_footer():
    t = "...본문...\n특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형) 165 \n"
    assert rider_of_page(t) == "특정임플란트치조골이식술치료보장특약A10"


def test_rider_of_page_main_terms_is_none():
    assert rider_of_page("보통약관 본문 ...\nThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) 38") is None


@pytest.mark.skipif(not (ROOT / "policy.pdf").exists(), reason="policy.pdf 없음")
def test_rider_map_finds_riders_from_toc():
    m = rider_map(ROOT / "policy.pdf")
    names = {v for v in m.values() if v}
    assert len(names) == 8  # 목차의 특약 8개 (대회 문서에 9개가 아님)
    assert m[160] == "특정임플란트치조골이식술치료보장특약A10"
    assert m[10] is None and m[231] is None


@needs("evalset/eval_set_v1_1.json", "baseline_pages.json")
def test_v1_1_rider_items_valid():
    items = load("evalset/eval_set_v1_1.json")
    pages = {p["page"]: p["text"] for p in load("baseline_pages.json")}
    r = [it for it in items if it["source"] == "gen_rider"]
    assert len(items) == 54 and len(r) == 19  # 생성 20개 중 사람 검토로 r04 제외 (evalset/review_decisions.json)
    for it in r:
        assert it["type"] == "특약지정"
        assert it["rider"] in it["question"]
        # 근거는 정답 쪽 중 적어도 한 곳(질문을 만든 쪽)에 원문 그대로 있다
        assert any(normalize(it["evidence_quote"]) in normalize(pages[p]) for p in it["gold_pages"]), it["id"]


@pytest.mark.skipif(not (ROOT / "policy.pdf").exists(), reason="policy.pdf 없음")
def test_rider_items_evidence_unique_to_rider_pages():
    items = [it for it in load("evalset/eval_set_v1_1.json") if it["source"] == "gen_rider"]
    pages = {p["page"]: normalize(p["text"]) for p in load("baseline_pages.json")}
    rmap = rider_map(ROOT / "policy.pdf")
    for it in items:
        ev = normalize(it["evidence_quote"])
        assert "\ufffd" not in it["evidence_quote"]
        for pg, txt in pages.items():
            if rmap[pg] != it["rider"]:
                assert ev not in txt, (it["id"], pg)
