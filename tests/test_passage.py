from rag import passage
from rag.evaluate import normalize


def test_clean_removes_markup_and_collapses_spaces():
    t = "###### 제3조  보험금의\n\n**지급사유** <u>재해</u>를<br>| 표 |\n|---|\n- ① 항목 <!-- Start of picture text -->끝"
    assert passage.clean(t) == "제3조 보험금의 지급사유 재해를 표 ① 항목 끝"


def _doc():
    body = "가나다라마바사아자차" * 30  # 300자
    text = "앞부분 " * 40 + body + " 뒷부분" * 40
    s = text.index(body)
    return text, {"c00000": (s, len(body))}


def test_fill_keeps_whole_chunk_and_respects_limit():
    text, starts = _doc()
    for back in (0.0, 0.5):
        out = passage.fill(text, starts, "c00000", limit=500, back=back)
        assert len(out) <= 500
        assert normalize(passage.clean(text[starts["c00000"][0]:sum(starts["c00000"])])) in normalize(out)


def test_fill_back_adds_text_before():
    text, starts = _doc()
    assert passage.fill(text, starts, "c00000", back=0.0).startswith("가나다")
    assert passage.fill(text, starts, "c00000", back=0.5).startswith("앞부분")
    assert passage.fill(text, starts, "c00000", back=0.0).rstrip().endswith("뒷부분")


def test_fill_never_cuts_long_chunk():
    text = "가" * 600
    out = passage.fill(text, {"c00000": (0, 600)}, "c00000", limit=500)
    assert len(out) == 500


def test_clean_drops_page_headers_and_footers_only_when_asked():
    t = ("보험금을 지급하지\n\n160\n\nSHINHAN LIFE 160\n\nThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) 161\n\n"
         "- 12 -\n\n보철치료보장특약A2(무배당, 갱신형) 162\n\n않습니다. 제3조 2항 및 30일 이내")
    assert passage.clean(t, drop_headers=True) == "보험금을 지급하지 않습니다. 제3조 2항 및 30일 이내"
    assert "SHINHAN LIFE" in passage.clean(t)  # 기본값은 예전과 같음 (run18a 재현)


def test_drop_headers_keeps_body_lines_with_numbers():
    t = "제2조 보험기간 1년\n\n보철치료보장특약A2(무배당, 갱신형)의 보험료는 30"
    assert passage.clean(t, drop_headers=True) == passage.clean(t)


def _list_doc():
    lead = "회사는 계약을 해지할 수 있습니다. 그러나 다음 중 한 가지에 해당되는 때에는 해지할 수 없습니다."
    items = " 1. 회사가 그 사실을 알았을 때 2. 3년이 지났을 때" + " 기타 내용" * 20
    text = "앞 조항 본문입니다. " * 10 + lead + "\n\n" + items + " 뒤 조항" * 60
    s = text.index(items.strip())
    return text, {"c00000": (s, len(items.strip()))}, lead


def test_lead_items_adds_previous_sentence_to_list_chunk():
    text, starts, lead = _list_doc()
    out = passage.fill(text, starts, "c00000", lead_items=True)
    assert out.startswith("그러나 다음 중 한 가지에 해당되는 때에는 해지할 수 없습니다. 1.")
    assert len(out) <= 500
    assert passage.fill(text, starts, "c00000").startswith("1.")  # 기본값은 예전과 같음 (run18a·run20p 재현)


def test_lead_items_leaves_other_chunks_alone():
    text, starts = _doc()
    assert passage.fill(text, starts, "c00000", lead_items=True) == passage.fill(text, starts, "c00000")


def _two_sided_doc():
    body = "가나다라마바사아자차" * 30  # 300자 청크
    text = "보철치료 크라운 지급 " * 30 + body + " 해지환급금 계산 방법" * 30
    s = text.index(body)
    return text, {"c00000": (s, len(body))}


def test_guided_fill_picks_side_matching_question():
    text, starts = _two_sided_doc()
    before = passage.guided_fill(text, starts, "c00000", "크라운 보철치료 보험금 지급")
    after = passage.guided_fill(text, starts, "c00000", "해지환급금은 어떻게 계산하나요")
    assert before.startswith("보철치료") or before.split()[0] in ("크라운", "지급")
    assert after.startswith("가나다")
    for out in (before, after):  # 원래 청크 글은 그대로 다 들어 있다
        assert "가나다라마바사아자차" * 30 in out.replace(" ", "")
        assert len(out) <= 500


def test_guided_fill_ties_fall_back_to_after():
    text, starts = _two_sided_doc()
    assert passage.guided_fill(text, starts, "c00000", "관련 없는 질문") == passage.fill(text, starts, "c00000")
