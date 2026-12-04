from rag import retrieve
from tools.embedding_diag import first_stage_pool

CHUNKS = [
    {"chunk_id": "c0", "text": "보험료 납입 연체 납입최고 해지", "page": 1, "page_end": 1},
    {"chunk_id": "c1", "text": "크라운치료 정의", "page": 2, "page_end": 2},
    {"chunk_id": "c2", "text": "보험료 납입 면제", "page": 3, "page_end": 3},
]


def test_first_stage_pool_keeps_first_stage_order_and_skips_reranker(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("리랭커를 부르면 안 된다")
    monkeypatch.setattr(retrieve, "rerank_scores", boom)
    cfg = {"retriever": {"method": "rerank", "k": 5, "candidates": 2, "model": "fake", "first": {"method": "bm25"}}}
    pools = first_stage_pool(cfg, CHUNKS, ["보험료 납입 연체"])
    expected = retrieve.search({"retriever": {"method": "bm25", "k": 2}}, CHUNKS, ["보험료 납입 연체"])
    assert [h["chunk_id"] for h in pools[0]] == [h["chunk_id"] for h in expected[0]]
    assert len(pools[0]) == 2
