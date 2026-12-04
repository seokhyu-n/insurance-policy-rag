from rag import retrieve
from rag.rider import detect_rider, tag_chunks

NAMES = ["보철치료보장특약A10", "크라운치료보장특약A10", "특정임플란트치조골이식술치료보장특약A10", "표준하체인수특약"]


def test_detect_rider_needs_word_teukyak_and_one_rider():
    assert detect_rider("크라운치료 특약 만기 되면 자동 연장돼요?", NAMES) == "크라운치료보장특약A10"
    assert detect_rider("임플란트 치조골이식 특약 해지되나요?", NAMES) == "특정임플란트치조골이식술치료보장특약A10"
    assert detect_rider("표준하체인수특약의 삭감 기간 중 사고는?", NAMES) == "표준하체인수특약"
    assert detect_rider("임플란트 보험금 지급이 늦어지면 이자가 붙나요?", NAMES) is None  # '특약'이라는 말이 없음
    assert detect_rider("보철이랑 크라운 특약 둘 다 들었는데요", NAMES) is None  # 특약 두 개
    assert detect_rider("청약 철회는 며칠 안에 하나요?", NAMES) is None


def test_tag_chunks_header_only_in_search_text():
    chunks = [{"chunk_id": "c0", "text": "원문", "page": 1, "page_end": 1}, {"chunk_id": "c1", "text": "본문", "page": 2, "page_end": 2}]
    tagged = tag_chunks(chunks, {1: None, 2: "크라운치료보장특약A10"}, header=True)
    assert tagged[0]["rider"] is None and "search_text" not in tagged[0]
    assert tagged[1]["text"] == "본문" and tagged[1]["search_text"] == "[크라운치료보장특약A10] 본문"


CHUNKS = [
    {"chunk_id": "c0", "text": "계약을 해지할 수 있습니다", "page": 10, "page_end": 10, "rider": None},
    {"chunk_id": "c1", "text": "계약을 해지할 수 있습니다", "page": 120, "page_end": 120, "rider": "크라운치료보장특약A10"},
    {"chunk_id": "c2", "text": "계약을 해지할 수 있습니다", "page": 160, "page_end": 160, "rider": "특정임플란트치조골이식술치료보장특약A10"},
    {"chunk_id": "c3", "text": "청약을 철회할 수 있습니다", "page": 11, "page_end": 11, "rider": None},
]


def test_rider_filter_restricts_to_that_riders_chunks():
    cfg = {"retriever": {"method": "bm25", "k": 5, "rider_filter": True}}
    res = retrieve.search(cfg, CHUNKS, ["크라운치료 특약도 해지할 수 있나요?", "청약 철회 가능한가요?"])
    assert [h["chunk_id"] for h in res[0]] == ["c1"]  # 크라운 특약 청크만
    assert res[1][0]["chunk_id"] == "c3"  # 특약 지정 없음: 전체에서 검색 (보통약관 청크가 1위)


def test_rider_filter_requires_tagged_chunks():
    import pytest

    plain = [{k: v for k, v in c.items() if k != "rider"} for c in CHUNKS]
    with pytest.raises(ValueError):
        retrieve.search({"retriever": {"method": "bm25", "k": 5, "rider_filter": True}}, plain, ["크라운 특약 해지"])


def test_search_text_used_for_search_but_text_returned():
    chunks = [{"chunk_id": "c0", "text": "해지 조항", "search_text": "[크라운치료보장특약A10] 해지 조항", "page": 1, "page_end": 1},
              {"chunk_id": "c1", "text": "해지 조항", "page": 2, "page_end": 2}]
    res = retrieve.search({"retriever": {"method": "bm25", "k": 2}}, chunks, ["크라운치료보장특약A10 해지"])[0]
    assert res[0]["chunk_id"] == "c0" and res[0]["text"] == "해지 조항"
