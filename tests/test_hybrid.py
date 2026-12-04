import numpy as np
import pytest

from rag import retrieve

TEXTS = [
    "보험계약자는 보험수익자를 변경할 수 있습니다.",          # c0
    "회사는 가산이율을 적용하여 보험금을 지급합니다.",          # c1
    "얼굴에 길이 10cm 이상의 흉터가 남은 경우 장해로 봅니다.",  # c2
    "청약을 철회한 경우 보험료를 돌려드립니다.",                # c3
]
CHUNKS = [{"chunk_id": f"c{i:05d}", "text": t, "page": i + 1, "page_end": i + 1} for i, t in enumerate(TEXTS)]


def test_tokenize_keeps_content_words_drops_particles():
    toks = retrieve.tokenize("보험수익자를 변경할 수 있나요?")
    assert "보험" in toks or "보험수익자" in toks or "수익자" in toks
    assert "를" not in toks and "?" not in toks


def test_bm25_finds_exact_keyword():
    res = retrieve.search({"retriever": {"method": "bm25", "k": 2}}, CHUNKS, ["흉터가 10cm 넘으면 장해인가요?"])
    assert res[0][0]["chunk_id"] == "c00002"
    assert len(res[0]) == 2


def _fake_embeddings(monkeypatch, query_like: int):
    d = np.eye(len(CHUNKS), dtype="float32")
    monkeypatch.setattr(retrieve, "embed_passages", lambda m, t: d)
    monkeypatch.setattr(retrieve, "embed_queries", lambda m, t: d[[query_like] * len(t)])


def test_hybrid_rrf_matches_formula(monkeypatch):
    # 하이브리드 점수 = BM25 순위와 벡터 순위로 계산한 Σ 1/(60 + 순위) 와 같아야 한다
    _fake_embeddings(monkeypatch, query_like=3)
    q = ["흉터가 10cm 넘으면 장해인가요?"]
    bm = retrieve.search({"retriever": {"method": "bm25", "k": 4}}, CHUNKS, q)[0]
    vec = retrieve.search({"embedder": "x", "retriever": {"method": "vector", "k": 4}}, CHUNKS, q)[0]
    assert bm[0]["chunk_id"] == "c00002" and vec[0]["chunk_id"] == "c00003"
    expected = {}
    for ranking in (bm, vec):
        for rank, h in enumerate(ranking, start=1):
            expected[h["chunk_id"]] = expected.get(h["chunk_id"], 0) + 1 / (60 + rank)
    cfg = {"embedder": "x", "retriever": {"method": "hybrid", "k": 4, "candidates": 4, "rrf_k": 60}}
    res = retrieve.search(cfg, CHUNKS, q)[0]
    assert {h["chunk_id"]: h["score"] for h in res} == {c: round(s, 5) for c, s in expected.items()}
    scores = [h["score"] for h in res]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_hybrid_honors_k(monkeypatch, k):
    _fake_embeddings(monkeypatch, query_like=0)
    cfg = {"embedder": "x", "retriever": {"method": "hybrid", "k": k, "candidates": 2}}
    res = retrieve.search(cfg, CHUNKS, ["보험수익자 변경"])[0]
    pool = {h["chunk_id"] for m in ("bm25", "vector")
            for h in retrieve.search({"embedder": "x", "retriever": {"method": m, "k": 2}}, CHUNKS, ["보험수익자 변경"])[0]}
    assert len(res) == min(k, len(pool))  # 합치는 범위는 방식별 후보 2개로 고정, k가 커도 늘지 않는다


def test_hybrid_top_k_is_prefix_of_larger_k(monkeypatch):
    # 실패 분석에서 k를 늘려도 앞부분 순위는 실제 제출(k=5)과 같아야 한다
    _fake_embeddings(monkeypatch, query_like=2)
    base = {"embedder": "x", "retriever": {"method": "hybrid", "candidates": 3}}
    small = retrieve.search({**base, "retriever": {**base["retriever"], "k": 2}}, CHUNKS, ["흉터 10cm"])[0]
    large = retrieve.search({**base, "retriever": {**base["retriever"], "k": 50}}, CHUNKS, ["흉터 10cm"])[0]
    assert large[:2] == small


def test_hybrid_is_deterministic(monkeypatch):
    _fake_embeddings(monkeypatch, query_like=1)
    cfg = {"embedder": "x", "retriever": {"method": "hybrid", "k": 4}}
    assert retrieve.search(cfg, CHUNKS, ["가산이율"]) == retrieve.search(cfg, CHUNKS, ["가산이율"])


def _fake_reranker(monkeypatch, prefer: str):
    # 텍스트에 prefer 단어가 있으면 높은 점수를 주는 가짜 리랭커 (모델을 받지 않는다)
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [1.0 if prefer in t else 0.0 for t in texts])


def test_rerank_reorders_first_stage_candidates(monkeypatch):
    _fake_embeddings(monkeypatch, query_like=0)
    _fake_reranker(monkeypatch, prefer="청약")
    cfg = {"embedder": "x", "retriever": {"method": "rerank", "k": 2, "candidates": 4, "model": "fake",
                                          "first": {"method": "hybrid", "candidates": 4}}}
    res = retrieve.search(cfg, CHUNKS, ["보험수익자 변경"])[0]
    assert res[0]["chunk_id"] == "c00003"  # 1차 검색에서는 낮았지만 리랭커가 1위로 올림
    assert len(res) == 2 and res[0]["score"] == 1.0


def test_rerank_only_uses_first_stage_pool(monkeypatch):
    _fake_embeddings(monkeypatch, query_like=0)
    _fake_reranker(monkeypatch, prefer="청약")
    cfg = {"embedder": "x", "retriever": {"method": "rerank", "k": 10, "candidates": 1, "model": "fake",
                                          "first": {"method": "hybrid", "candidates": 1}}}
    res = retrieve.search(cfg, CHUNKS, ["보험수익자 변경"])[0]
    assert len(res) == 1  # 후보 1개만 다시 채점한다 (k가 커도 늘지 않음)
