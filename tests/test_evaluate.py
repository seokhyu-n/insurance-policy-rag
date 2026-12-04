import pytest

from rag.evaluate import bigram_coverage, is_correct, score, normalize


def test_coverage_identical():
    assert bigram_coverage("보험금을 지급합니다", "보험금을 지급합니다") == 1.0


def test_coverage_ignores_whitespace_and_markdown():
    gold = "치아 전체를 금속 등의 재료로 씌우는 치료를 말합니다."
    passage = "## 제2조의5\n- 치아 전체를 금속 등의 재\n료로 **씌우는** 치료를 말합니다."
    assert bigram_coverage(gold, passage) == 1.0


def test_coverage_partial_below_threshold():
    assert bigram_coverage("가나다라마바사아자차", "가나다라") < 0.7


def test_page_overlap_uses_page_end():
    hit = {"text": "같은 문장입니다", "page": 38, "page_end": 39}
    assert is_correct(hit, {"evidence_quote": "같은 문장입니다", "gold_pages": [39]})


def test_same_text_wrong_page_is_miss_when_rider_set():
    hit = {"text": "같은 문장입니다", "page": 120, "page_end": 120}
    assert not is_correct(hit, {"evidence_quote": "같은 문장입니다", "gold_pages": [39], "rider": "보철치료보장특약A10"})


def test_no_rider_ignores_page():
    hit = {"text": "같은 문장입니다", "page": 120, "page_end": 120}
    item = {"evidence_quote": "같은 문장입니다", "gold_pages": [39], "rider": None}
    assert is_correct(hit, item)
    assert not is_correct(hit, item, strict=True)  # 엄격 규칙은 모든 문항에 쪽 겹침
    assert score([[hit]], [item])["hit@1"] == 1.0
    assert score([[hit]], [item], strict=True)["hit@1"] == 0.0


def test_br_and_table_separators_ignored():
    gold = "치아 전체를 씌우는<br>치료를 말합니다."
    clean = "치아 전체를 씌우는 치료를 말합니다."
    assert bigram_coverage(gold, clean) == 1.0
    assert bigram_coverage(clean, gold.replace("<br>", "<br/>")) == 1.0
    table = "| 구분 | 금액 |\n|---|:---:|\n| 보철 | 10만원 |"
    assert normalize(table) == "구분금액보철10만원"
    assert normalize("가-나") == "가-나"  # 하이픈 1~2개는 그대로


def test_score_length_mismatch_raises():
    item = {"evidence_quote": "정답 문장", "gold_pages": [1]}
    with pytest.raises(ValueError):
        score([[]], [item, item])


def test_mrr_counts_first_hit_only():
    item = {"evidence_quote": "정답 문장", "gold_pages": [1]}
    good = {"text": "정답 문장", "page": 1, "page_end": 1}
    bad = {"text": "무관", "page": 9, "page_end": 9}
    s = score([[bad, good, good, bad, bad]], [item])
    assert s["mrr@5"] == 0.5 and s["hit@1"] == 0.0 and s["hit@5"] == 1.0
    assert s["first_hit_rank"] == [2]


def test_empty_gold_is_zero_and_never_correct():
    assert bigram_coverage("", "아무 문장") == 0.0
    assert bigram_coverage("가", "가나다") == 0.0
    hit = {"text": "아무 문장", "page": 1, "page_end": 1}
    assert not is_correct(hit, {"evidence_quote": " \n", "gold_pages": [1]})


def test_short_results_and_no_hit():
    item = {"evidence_quote": "정답 문장", "gold_pages": [1]}
    bad = {"text": "무관", "page": 9, "page_end": 9}
    s = score([[bad], []], [item, item])
    assert s["first_hit_rank"] == [None, None]
    assert s["mrr@5"] == 0.0 and s["hit@5"] == 0.0 and s["n"] == 2


def test_k_limits_rank():
    item = {"evidence_quote": "정답 문장", "gold_pages": [1]}
    good = {"text": "정답 문장", "page": 1, "page_end": 1}
    bad = {"text": "무관", "page": 9, "page_end": 9}
    s = score([[bad] * 5 + [good]], [item])
    assert s["first_hit_rank"] == [None]


def test_normalize_leading_dash_only_at_line_start():
    assert normalize("- 가나\n- 다-라") == "가나다-라"
