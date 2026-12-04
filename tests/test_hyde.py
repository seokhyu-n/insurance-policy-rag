from rag import hyde, retrieve


def _fake(monkeypatch, mapping, fail=()):
    calls = []

    def call(model, system, user, schema=None, max_tokens=1024):
        q = user.removeprefix("질문: ")
        calls.append(q)
        if q in fail:
            raise RuntimeError("잘림")
        return {"text": "", "json": {"passage": mapping.get(q, "")}, "cached": False, "cost_usd": 0.0}
    monkeypatch.setattr(hyde.llm, "call", call)
    return calls


def test_hyde_falls_back_to_question(tmp_path, monkeypatch):
    monkeypatch.setattr(hyde, "STORE_DIR", tmp_path)
    monkeypatch.setattr(hyde, "_stores", {})
    _fake(monkeypatch, {"빈 응답": ""}, fail={"실패"})
    assert hyde.hyde_text("실패", "m") == "실패"
    assert hyde.hyde_text("빈 응답", "m") == "빈 응답"


def test_hyde_store_used_before_llm(tmp_path, monkeypatch):
    monkeypatch.setattr(hyde, "STORE_DIR", tmp_path)
    monkeypatch.setattr(hyde, "_stores", {})
    hyde.save_store("m", {"질문": "가상 조항"})
    calls = _fake(monkeypatch, {})
    assert hyde.hyde_text("질문", "m") == "가상 조항" and calls == []


def test_hyde_candidates_added_to_first_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(hyde, "STORE_DIR", tmp_path)
    monkeypatch.setattr(hyde, "_stores", {})
    _fake(monkeypatch, {"이가 아파요": "치아우식증 치수치료 보험금 지급"})
    seen = []
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: seen.append(list(texts)) or [0.0] * len(texts))
    chunks = [{"chunk_id": f"c{i}", "text": t, "page": i + 1, "page_end": i + 1} for i, t in enumerate(
        ["치아우식증으로 치수치료를 받은 경우 보험금을 지급합니다", "보험료 납입 연체 시 납입최고", "계약 전 알릴 의무",
         "청약 철회 기간", "이가 아파요 문의 안내"])]
    base = {"method": "rerank", "k": 2, "candidates": 1, "model": "fake", "first": {"method": "bm25"}}
    retrieve.search({"retriever": base}, chunks, ["이가 아파요"])
    retrieve.search({"retriever": {**base, "hyde": {"model": "m"}}}, chunks, ["이가 아파요"])
    assert len(seen[0]) == 1 and "문의 안내" in seen[0][0]
    assert len(seen[1]) == 2 and any("치수치료" in t for t in seen[1])  # 가상 문장으로 찾은 후보가 더해짐


def test_inject_shows_hyde_top_hits_to_llm(tmp_path, monkeypatch):
    """run24: bge 상위 top개 밖에 있던 HyDE 상위 문단을 LLM 후보 끝에 더한다(질문마다 LLM이 보는 개수가 늘어남)."""
    from rag import llm_rerank

    monkeypatch.setattr(hyde, "STORE_DIR", tmp_path)
    monkeypatch.setattr(hyde, "_stores", {})
    _fake(monkeypatch, {"q": "해지환급금 계산"})
    chunks = [{"chunk_id": f"c{i}", "text": t, "page": i + 1, "page_end": i + 1} for i, t in enumerate(
        ["보험금 지급", "보험금 지급 사유", "보험금 지급 제한", "해지환급금 계산 방법"])]
    # bge는 c3(해지환급금)을 맨 뒤로 민다
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [3.0 if "보험금" in t else 0.0 for t in texts])
    seen = []

    def fake_rerank_all(questions, pools, cfg, tops=None):
        seen.append([[h["chunk_id"] for h in p[:t]] for p, t in zip(pools, tops)])
        return pools
    monkeypatch.setattr(llm_rerank, "rerank_all", fake_rerank_all)
    base = {"method": "rerank", "k": 3, "candidates": 4, "model": "fake", "first": {"method": "bm25"},
            "hyde": {"model": "m"}}
    cfg = {"retriever": {**base, "llm_rerank": {"model": "x", "top": 2, "inject": {"n": 1}}}}
    retrieve.search(cfg, chunks, ["q"])
    assert seen[0][0][:2] == ["c0", "c1"] and seen[0][0][2] == "c3"  # bge 상위 2개 + HyDE 1위(c3)
    cfg_no = {"retriever": {**base, "llm_rerank": {"model": "x", "top": 2, "inject": {"n": 1}}}}
    cfg_no["retriever"].pop("hyde")
    import pytest
    with pytest.raises(ValueError):
        retrieve.search(cfg_no, chunks, ["q"])
