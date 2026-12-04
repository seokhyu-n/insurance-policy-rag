from rag.chunk import MIN_LEN, chunk
from tests.needs import needs_policy

PAGES = [
    {"page": 1, "text": "###### 제1조 목적 \n\n- ① 이 약관은 보험계약의 내용을 정합니다. " + "가" * 120 + " \n\n- ② 짧은 항."},
    {"page": 2, "text": "###### 제2조 용어의 정의 \n\n- ① " + "나" * 300 + " \n\n   1. 첫째 호 " + "다" * 200},
]


def test_clause_chunks_within_size_and_cover_pages():
    rows = chunk(PAGES, "clause", 500, 0)
    assert all(len(r["text"]) <= 500 for r in rows)
    assert rows[0]["page"] == 1 and rows[-1]["page_end"] == 2
    assert [r["chunk_id"] for r in rows] == [f"c{i:05d}" for i in range(len(rows))]


def test_clause_splits_at_article_boundary():
    rows = chunk(PAGES, "clause", 500, 0)
    starts = [r["text"].lstrip("- #\n ") for r in rows]
    assert any(s.startswith("제2조") for s in starts)  # 제2조가 새 조각의 시작
    assert not any("제1조" in r["text"] and "제2조" in r["text"] for r in rows)


def test_clause_merges_short_pieces():
    rows = chunk(PAGES, "clause", 500, 0)
    # '- ② 짧은 항.'처럼 짧은 조각은 혼자 남지 않고 이웃과 합쳐진다
    assert all(len(r["text"]) >= MIN_LEN or len(rows) == 1 for r in rows if "짧은 항" in r["text"])


@needs_policy
def test_recursive_unchanged_default():
    # 기존 recursive 청커는 그대로 (run01~run05 재현)
    import baseline
    from rag.parse import parse

    pages = parse("pymupdf4llm")
    assert chunk(pages, "recursive", 500, 100) == baseline.chunk(pages)
