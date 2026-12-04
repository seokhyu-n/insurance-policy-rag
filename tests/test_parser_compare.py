from tools.parser_compare import evidence_kept, pick_pages

EVIDENCE = "피보험자가 보험기간 중 치아우식증으로 진단확정되고 크라운치료를 받은 경우 보험금을 지급합니다"


def test_evidence_kept_when_one_page_has_it():
    pages = [{"page": 1, "text": "다른 내용"}, {"page": 2, "text": "| " + EVIDENCE + " |"}]
    assert evidence_kept(EVIDENCE, pages)


def test_evidence_not_kept_when_split_or_missing():
    half = len(EVIDENCE) // 2
    pages = [{"page": 1, "text": EVIDENCE[:half]}, {"page": 2, "text": EVIDENCE[half:]}]
    assert not evidence_kept(EVIDENCE, pages)


def test_pick_pages_fixed_and_includes_lecture_pages():
    pages = [{"page": p, "text": "| 표 |" if p % 10 == 0 else "본문"} for p in range(1, 295)]
    a, b = pick_pages(pages, n=6, seed=0), pick_pages(pages, n=6, seed=0)
    assert a == b and len(a) == 6
    assert {38, 78} <= set(a)
    assert all(p in (38, 78) or p % 10 == 0 for p in a)
