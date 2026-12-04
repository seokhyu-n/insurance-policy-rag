import pytest

from rag import retrieve, rewrite
from tests.needs import needs


def _fake_llm(monkeypatch, mapping, fail=()):
    def call(model, system, user, schema=None, max_tokens=1024):
        q = user.removeprefix("질문: ")
        if q in fail:
            raise RuntimeError("잘림")
        return {"text": "", "json": {"query": mapping.get(q, "")}, "cached": False, "cost_usd": 0.0}
    monkeypatch.setattr(rewrite.llm, "call", call)


def test_first_stage_queries_modes(monkeypatch):
    _fake_llm(monkeypatch, {"이가 썩었어요": "치아우식증 치료"})
    assert rewrite.first_stage_queries(["이가 썩었어요"], None) == ["이가 썩었어요"]
    assert rewrite.first_stage_queries(["이가 썩었어요"], {"mode": "replace"}) == ["치아우식증 치료"]
    assert rewrite.first_stage_queries(["이가 썩었어요"], {"mode": "append"}) == ["이가 썩었어요 치아우식증 치료"]
    with pytest.raises(ValueError):
        rewrite.first_stage_queries(["q"], {"mode": "other"})


def test_skip_pattern_keeps_original_question(monkeypatch):
    _fake_llm(monkeypatch, {"장해 지급률이 몇 퍼센트?": "장해분류표 지급률", "이가 썩었어요": "치아우식증 치료"})
    qs = ["장해 지급률이 몇 퍼센트?", "이가 썩었어요"]
    cfg = {"mode": "replace", "skip_pattern": "지급률|분류표"}
    # 패턴에 걸린 질문은 다시 쓰지 않고, 나머지는 그대로 다시 쓴다
    assert rewrite.first_stage_queries(qs, cfg) == ["장해 지급률이 몇 퍼센트?", "치아우식증 치료"]
    # skip_as "append": 걸린 질문만 원래 질문 + 바꾼 검색어
    assert rewrite.first_stage_queries(qs, {**cfg, "skip_as": "append"}) == [
        "장해 지급률이 몇 퍼센트? 장해분류표 지급률", "치아우식증 치료"]
    with pytest.raises(ValueError):
        rewrite.first_stage_queries(qs, {**cfg, "skip_as": "other"})


def test_rewrite_falls_back_to_original(monkeypatch):
    _fake_llm(monkeypatch, {"빈 응답": ""}, fail={"실패"})
    assert rewrite.rewrite_query("실패") == "실패"      # API 실패·잘림이면 원래 질문
    assert rewrite.rewrite_query("빈 응답") == "빈 응답"  # 빈 검색어여도 원래 질문


CHUNKS = [
    {"chunk_id": "c0", "text": "치아우식증으로 치수치료를 받은 경우 보험금을 지급합니다", "page": 1, "page_end": 1},
    {"chunk_id": "c1", "text": "보험료 납입이 연체되면 납입최고 기간을 둡니다", "page": 2, "page_end": 2},
]


def test_rerank_uses_rewritten_first_stage_and_original_for_reranker(monkeypatch):
    _fake_llm(monkeypatch, {"이가 썩어서 신경 치료했어요": "치아우식증 치수치료"})
    seen = []
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: seen.append(q) or [0.0] * len(texts))
    cfg = {"retriever": {"method": "rerank", "k": 1, "candidates": 1, "model": "fake",
                         "first": {"method": "bm25"}, "rewrite": {"mode": "replace"}}}
    res = retrieve.search(cfg, CHUNKS, ["이가 썩어서 신경 치료했어요"])[0]
    assert res[0]["chunk_id"] == "c0"                 # 다시 쓴 검색어로 1차 검색해서 c0을 찾음
    assert seen == ["이가 썩어서 신경 치료했어요"]      # 리랭커는 원래 질문


def test_store_is_used_before_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "STORE_DIR", tmp_path)
    monkeypatch.setattr(rewrite, "_stores", {})
    rewrite.save_store("m", {"이가 썩었어요": "치아우식증 치료"})
    def boom(*a, **k):
        raise AssertionError("저장 파일이 있으면 LLM을 부르지 않아야 한다")
    monkeypatch.setattr(rewrite.llm, "call", boom)
    assert rewrite.rewrite_query("이가 썩었어요", "m") == "치아우식증 치료"


def test_store_ignored_when_prompt_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "STORE_DIR", tmp_path)
    rewrite.save_store("m", {"q": "old"})
    monkeypatch.setattr(rewrite, "SYSTEM", rewrite.SYSTEM + "\n- 새 규칙")
    assert rewrite.load_store("m") == {}  # 프롬프트가 바뀌면 예전 검색어를 쓰지 않는다


@needs("data/rewrites/claude-haiku-5-5.json", "submission_template.json", "evalset/eval_set_v2.json")
def test_committed_store_covers_contest_and_eval_questions():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    store = rewrite.load_store("claude-haiku-5-5")
    contest = [it["question"] for it in json.loads((root / "submission_template.json").read_text(encoding="utf-8"))["results"]]
    evalq = [it["question"] for it in json.loads((root / "evalset" / "eval_set_v2.json").read_text(encoding="utf-8"))]
    assert all(q in store for q in contest + evalq)


def test_also_original_adds_candidates_found_only_by_original_question(monkeypatch):
    # 바꾼 검색어는 c1(연체)만 찾고, 원래 질문은 c0(치아우식증)을 찾는다 → 둘 다 1차 후보에 들어와야 한다
    _fake_llm(monkeypatch, {"치아우식증 보험금": "보험료 납입 연체"})
    seen = []
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: seen.append(list(texts)) or [0.0] * len(texts))
    base = {"method": "rerank", "k": 2, "candidates": 1, "model": "fake", "first": {"method": "bm25"}}
    only_rw = {"retriever": {**base, "rewrite": {"mode": "replace"}}}
    both = {"retriever": {**base, "rewrite": {"mode": "replace", "also_original": True}}}
    # BM25 IDF가 0이 되지 않도록 관계없는 문단을 더한다 (문단 2개뿐이면 모든 낱말의 가중치가 0)
    chunks = CHUNKS + [{"chunk_id": f"x{i}", "text": t, "page": 3 + i, "page_end": 3 + i}
                       for i, t in enumerate(["계약 전 알릴 의무", "청약 철회 기간", "보험기간 만료"])]
    retrieve.search(only_rw, chunks, ["치아우식증 보험금"])
    retrieve.search(both, chunks, ["치아우식증 보험금"])
    assert len(seen[0]) == 1 and "연체" in seen[0][0]
    assert len(seen[1]) == 2  # 원래 질문으로 찾은 후보가 더해짐 (후보 수 = candidates × 2 이하)
    assert any("치아우식증" in t for t in seen[1])
