"""chatbot.highlight: 근거 원문에서 답변 인용(quote)과 겹치는 곳을 코드로 찾는다(LLM 호출 없음)."""

from chatbot import highlight as hl

TEXT = ("제3조(보험금의 지급사유) 회사는 피보험자가 크라운치료를 받은 경우 보험금을 지급합니다.\n"
        "다만, 임시 크라운은 제외합니다. 연간 3개를 한도로 합니다.")


def _marked(text, spans):
    return [text[a:b] for a, b in spans]


def test_exact_quote_found():
    spans = hl.highlight_spans(TEXT, ["크라운치료를 받은 경우 보험금을 지급합니다"])
    assert _marked(TEXT, spans) == ["크라운치료를 받은 경우 보험금을 지급합니다"]


def test_whitespace_and_linebreak_differences_tolerated():
    """원문은 줄바꿈·겹친 공백이 있고 인용은 한 줄로 적은 경우."""
    text = "회사는 피보험자가\n크라운치료를  받은 경우 보험금을 지급합니다."
    spans = hl.highlight_spans(text, ["피보험자가 크라운치료를 받은 경우"])
    assert _marked(text, spans) == ["피보험자가\n크라운치료를  받은 경우"]


def test_paraphrased_quote_highlights_matching_sentence():
    """인용이 원문과 조금 다르면(기호 빠짐 등) 가장 많이 겹치는 문장을 통째로 강조."""
    spans = hl.highlight_spans(TEXT, ["다만 임시 크라운은 제외합니다"])  # 쉼표가 빠짐
    assert _marked(TEXT, spans) == ["다만, 임시 크라운은 제외합니다."]


def test_unrelated_quote_no_highlight():
    assert hl.highlight_spans(TEXT, ["골절로 입원한 경우 입원비를 지급합니다"]) == []


def test_multiple_quotes_merged_and_sorted():
    spans = hl.highlight_spans(TEXT, ["연간 3개를 한도로 합니다", "보험금을 지급합니다"])
    assert spans == sorted(spans)
    assert _marked(TEXT, spans) == ["보험금을 지급합니다", "연간 3개를 한도로 합니다"]


def test_overlapping_spans_merged():
    spans = hl.highlight_spans(TEXT, ["크라운치료를 받은 경우", "받은 경우 보험금을"])
    assert _marked(TEXT, spans) == ["크라운치료를 받은 경우 보험금을"]


def test_empty_or_tiny_quote_ignored():
    assert hl.highlight_spans(TEXT, ["", " ", "다"]) == []


def test_attach_highlights_only_cited_chunks():
    hits = [{"chunk_id": "c1", "text": TEXT}, {"chunk_id": "c2", "text": "보험금을 지급합니다"}]
    cits = [{"chunk_id": "c1", "page": 1, "clause": "", "quote": "보험금을 지급합니다"}]
    out = hl.attach(hits, cits)
    assert _marked(TEXT, out[0]["highlights"]) == ["보험금을 지급합니다"]
    assert out[1]["highlights"] == []  # 인용하지 않은 청크는 강조 없음


def test_spacing_only_difference_is_exact():
    """띄어쓰기만 다르면 그대로 찾기로 그 자리만 강조."""
    spans = hl.highlight_spans(TEXT, ["임시크라운은 제외 합니다"])
    assert _marked(TEXT, spans) == ["임시 크라운은 제외합니다"]


def test_ellipsis_quote_split_into_parts():
    """모델이 인용을 'A ... B'로 줄여 쓰면 조각마다 따로 찾는다."""
    spans = hl.highlight_spans(TEXT, ["회사는 피보험자가 ... 보험금을 지급합니다. … 연간 3개를 한도로"])
    assert _marked(TEXT, spans) == ["회사는 피보험자가", "보험금을 지급합니다.", "연간 3개를 한도로"]


def test_table_quote_highlights_pieces_not_whole_row():
    """모델이 표를 한 줄로 옮겨 인용하면 칸 단위 조각만 강조(문장 통째로 하지 않음)."""
    text = ("| 재료 | 금액 |\n| 아말감, 글래스아이노머 | 보험가입금액의 0.4% |\n"
            "| 금, 도재 | 보험가입금액의 1% | 기타 설명이 아주 길게 이어지는 칸입니다 |")
    spans = hl.highlight_spans(text, ["아말감, 글래스아이노머 | 보험가입금액의 0.4%"])
    assert "".join(_marked(text, spans)).replace(" ", "") in "아말감,글래스아이노머|보험가입금액의0.4%"
    assert "기타" not in "".join(_marked(text, spans))


def test_br_tags_in_table_cells_ignored():
    text = "|충전<br>치료|보험가입금액의 0.4%<br>(다만, 1년 미만에<br>치료한 경우 0.2%)|\n|기타|1%|"
    spans = hl.highlight_spans(text, ["보험가입금액의 0.4% (다만, 1년 미만에 치료한 경우 0.2%)"])
    marked = "".join(_marked(text, spans))
    assert "0.4%" in marked and "0.2%" in marked and "기타" not in marked and "충전" not in marked
