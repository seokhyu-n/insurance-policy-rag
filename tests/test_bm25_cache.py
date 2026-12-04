"""BM25 색인 캐시 (챗봇용 속도 개선, 12/2): 같은 청크 글이면 색인을 한 번만 만들고, 점수는 캐시가 없을 때와 똑같아야 한다."""

import numpy as np
from rank_bm25 import BM25Okapi

from rag import retrieve

TEXTS = ["보험계약자는 보험수익자를 변경할 수 있습니다.", "회사는 가산이율을 적용하여 보험금을 지급합니다.",
         "얼굴에 흉터가 남은 경우 장해로 봅니다.", "청약을 철회한 경우 보험료를 돌려드립니다."]
CHUNKS = [{"chunk_id": f"c{i:05d}", "text": t, "page": 1, "page_end": 1} for i, t in enumerate(TEXTS)]
QS = ["흉터가 남으면 장해인가요?", "보험수익자 변경"]


def _count_tokenize(monkeypatch):
    calls = [0]
    real = retrieve.tokenize

    def counting(text):
        calls[0] += 1
        return real(text)

    monkeypatch.setattr(retrieve, "tokenize", counting)
    return calls


def test_bm25_index_built_once_for_same_chunks(monkeypatch):
    retrieve._bm25_cache.clear()
    calls = _count_tokenize(monkeypatch)
    retrieve._bm25_scores(CHUNKS, QS)
    first = calls[0]
    retrieve._bm25_scores(CHUNKS, QS)
    assert calls[0] - first == len(QS)  # 두 번째는 질문만 토큰화


def test_bm25_cache_scores_identical_to_fresh_index():
    retrieve._bm25_cache.clear()
    fresh = BM25Okapi([retrieve.tokenize(c["text"]) for c in CHUNKS])
    expected = np.array([fresh.get_scores(retrieve.tokenize(q)) for q in QS])
    retrieve._bm25_scores(CHUNKS, QS)
    assert np.array_equal(retrieve._bm25_scores(CHUNKS, QS), expected)


def test_bm25_cache_separates_different_chunks():
    retrieve._bm25_cache.clear()
    a = retrieve._bm25_scores(CHUNKS, QS)
    b = retrieve._bm25_scores(CHUNKS[:2], QS)  # 특약 필터처럼 일부 청크만
    assert a.shape == (2, 4) and b.shape == (2, 2)
    assert len(retrieve._bm25_cache) == 2


def test_bm25_cache_uses_search_text():
    retrieve._bm25_cache.clear()
    tagged = [{**c, "search_text": f"[특약] {c['text']}"} for c in CHUNKS]
    retrieve._bm25_scores(CHUNKS, QS)
    retrieve._bm25_scores(tagged, QS)
    assert len(retrieve._bm25_cache) == 2  # 머리말이 다르면 다른 색인
