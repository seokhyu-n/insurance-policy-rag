from rag import llm_rerank, retrieve

CANDS = [{"chunk_id": f"c{i}", "text": f"문단 {i}", "page": i + 1, "page_end": i + 1} for i in range(4)]


def _fake_llm(monkeypatch, ranking=None, fail=False):
    calls = []

    def call(model, system, user, schema=None, max_tokens=1024):
        calls.append(user)
        if fail:
            raise RuntimeError("API 오류")
        return {"text": "", "json": {"ranking": ranking}, "cached": False, "cost_usd": 0.0}
    monkeypatch.setattr(llm_rerank.llm, "call", call)
    return calls


def _isolate_store(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_rerank, "STORE_DIR", tmp_path)
    monkeypatch.setattr(llm_rerank, "_stores", {})


def test_llm_order_first_then_rest_in_original_order(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[2, 0, 2, 9])  # 중복·범위 밖 번호는 버린다
    out = llm_rerank.rerank_one("질문", CANDS, "m")
    assert [c["chunk_id"] for c in out] == ["c2", "c0", "c1", "c3"]


def test_falls_back_to_original_order_on_error(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, fail=True)
    assert [c["chunk_id"] for c in llm_rerank.rerank_one("질문", CANDS, "m")] == ["c0", "c1", "c2", "c3"]


def test_store_saved_and_used_before_llm(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[3])
    llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4})
    monkeypatch.setattr(llm_rerank, "_stores", {})
    calls = _fake_llm(monkeypatch, fail=True)
    out = llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4})[0]
    assert out[0]["chunk_id"] == "c3" and calls == []  # 저장 파일에서 읽어 API를 부르지 않음


def test_store_ignored_when_prompt_changes(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[3])
    llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4})
    monkeypatch.setattr(llm_rerank, "_stores", {})
    monkeypatch.setattr(llm_rerank, "SYSTEM", llm_rerank.SYSTEM + "\n- 새 규칙")
    assert llm_rerank.load_store("m") == {}


def test_only_top_candidates_go_to_llm(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    calls = _fake_llm(monkeypatch, ranking=[1])
    out = llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 2})[0]
    assert [c["chunk_id"] for c in out] == ["c1", "c0", "c2", "c3"]
    assert "문단 2" not in calls[0]


def test_llm_sees_top_candidates_even_when_k_is_smaller(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[1])
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [float(-i) for i in range(len(texts))])
    chunks = [{"chunk_id": "a", "text": "보험료 납입", "page": 1, "page_end": 1},
              {"chunk_id": "b", "text": "보험료 연체", "page": 2, "page_end": 2}]
    cfg = {"retriever": {"method": "rerank", "k": 1, "candidates": 2, "model": "fake", "first": {"method": "bm25"},
                         "llm_rerank": {"model": "m", "top": 2}}}
    plain = retrieve.search({"retriever": {**cfg["retriever"], "k": 2, "llm_rerank": None}}, chunks, ["보험료"])[0]
    out = retrieve.search(cfg, chunks, ["보험료"])[0]
    assert [h["chunk_id"] for h in out] == [plain[1]["chunk_id"]]  # k=1이어도 LLM은 2개를 보고 2위를 1위로 올림


def test_search_applies_llm_rerank_only_when_configured(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[1])
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [float(-i) for i in range(len(texts))])
    chunks = [{"chunk_id": "a", "text": "보험료 납입", "page": 1, "page_end": 1},
              {"chunk_id": "b", "text": "보험료 연체", "page": 2, "page_end": 2}]
    base = {"retriever": {"method": "rerank", "k": 2, "candidates": 2, "model": "fake", "first": {"method": "bm25"}}}
    plain = retrieve.search(base, chunks, ["보험료"])[0]
    cfg = {"retriever": {**base["retriever"], "llm_rerank": {"model": "m", "top": 2}}}
    llm = retrieve.search(cfg, chunks, ["보험료"])[0]
    assert [h["chunk_id"] for h in llm] == [plain[1]["chunk_id"], plain[0]["chunk_id"]]


def test_merge_rrf_equal_weights():
    bge = CANDS  # c0, c1, c2, c3
    llm_order = [CANDS[2], CANDS[0], CANDS[1], CANDS[3]]
    out = llm_rerank.merge_rrf(llm_order, bge)
    # c0: 1/61+1/60, c2: 1/60+1/62, c1: 1/62+1/61, c3: 1/63+1/63
    assert [c["chunk_id"] for c in out] == ["c0", "c2", "c1", "c3"]


def test_dedupe_drops_repeated_text_and_keeps_order():
    hits = [{"chunk_id": "a", "text": "같음"}, {"chunk_id": "b", "text": "같음"}, {"chunk_id": "c", "text": "다름"}]
    assert [h["chunk_id"] for h in retrieve.dedupe_hits(hits)] == ["a", "c"]


def test_search_with_merge_and_dedupe(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[0, 1])  # 같은 글 두 개를 1·2위로 → 빼지 않으면 Top-2가 같은 글
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [3.0 if t.startswith("보험료 납입") else 0.0 for t in texts])
    chunks = [{"chunk_id": "a", "text": "보험료 납입 연체", "page": 1, "page_end": 1},
              {"chunk_id": "b", "text": "보험료 납입 연체", "page": 2, "page_end": 2},
              {"chunk_id": "c", "text": "보험료 면제", "page": 3, "page_end": 3}]
    cfg = {"retriever": {"method": "rerank", "k": 2, "candidates": 3, "model": "fake", "first": {"method": "bm25"},
                         "dedupe": True, "llm_rerank": {"model": "m", "top": 3, "merge": "rrf"}}}
    out = retrieve.search(cfg, chunks, ["보험료 납입 연체"])[0]
    assert len(out) == 2 and len({h["text"] for h in out}) == 2  # 같은 글은 한 번만, 그래도 k개를 채움


def test_keep_llm_top_n_then_base_order():
    base = CANDS  # c0, c1, c2, c3
    llm_order = [CANDS[3], CANDS[2], CANDS[0], CANDS[1]]  # LLM은 c3, c2를 위로
    out = llm_rerank.keep_top(llm_order, base, n=1)
    assert [c["chunk_id"] for c in out] == ["c3", "c0", "c1", "c2"]  # LLM 1위만 지키고 나머지는 bge 순서


def test_search_keep_puts_dropped_bge_top_back_into_top_k(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[1, 2])  # LLM이 bge 1위(a)를 빼고 b, c를 고름
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [float(-i) for i in range(len(texts))])
    chunks = [{"chunk_id": x, "text": f"보험료 {x}", "page": i + 1, "page_end": i + 1} for i, x in enumerate("abc")]
    cfg = {"retriever": {"method": "rerank", "k": 2, "candidates": 3, "model": "fake", "first": {"method": "bm25"},
                         "llm_rerank": {"model": "m", "top": 3, "keep": 1}}}
    plain = retrieve.search({"retriever": {**cfg["retriever"], "llm_rerank": None, "k": 3}}, chunks, ["보험료"])[0]
    out = retrieve.search(cfg, chunks, ["보험료"])[0]
    assert out[0]["chunk_id"] == plain[1]["chunk_id"]  # LLM의 1위는 그대로
    assert out[1]["chunk_id"] == plain[0]["chunk_id"]  # 2위 자리에는 LLM이 뺀 bge 1위


def test_effort_passed_and_stored_in_separate_file(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    got = []

    def call(model, system, user, schema=None, max_tokens=1024, effort=None):
        got.append(effort)
        return {"text": "", "json": {"ranking": [1]}, "cached": False, "cost_usd": 0.0}
    monkeypatch.setattr(llm_rerank.llm, "call", call)
    llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4, "effort": "high"})
    assert got == ["high"]
    assert (tmp_path / "m-effort-high.json").exists() and not (tmp_path / "m.json").exists()


def test_permute_reverse_asks_both_orders_and_merges(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    users = []

    def call(model, system, user, schema=None, max_tokens=1024, effort=None):
        users.append(user)
        forward = user.index("문단 0") < user.index("문단 3")
        # 정순 [c0,c1,c2,c3]에서는 c2, c3를 / 역순 [c3,c2,c1,c0]에서는 c3(0번), c1(2번)을 고른다
        order = [2, 3] if forward else [0, 2]
        return {"text": "", "json": {"ranking": order}, "cached": False, "cost_usd": 0.0}
    monkeypatch.setattr(llm_rerank.llm, "call", call)
    out = llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4, "permute": "reverse"})[0]
    assert len(users) == 2  # 원래 순서 + 거꾸로
    # 정순 결과 c2,c3,c0,c1 / 역순 결과 c3,c1,c0,c2 (나머지는 원래 순서) → RRF: c3(2위+1위)가 1위
    assert out[0]["chunk_id"] == "c3"
    assert {c["chunk_id"] for c in out} == {"c0", "c1", "c2", "c3"}


def test_permute_reuses_stored_original_order(tmp_path, monkeypatch):
    _isolate_store(tmp_path, monkeypatch)
    _fake_llm(monkeypatch, ranking=[1])
    llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4})  # 원래 순서 결과가 저장됨
    calls = _fake_llm(monkeypatch, ranking=[1])
    llm_rerank.rerank_all(["질문"], [CANDS], {"model": "m", "top": 4, "permute": "reverse"})
    assert len(calls) == 1  # 거꾸로 순서만 새로 물음


def test_near_dedupe_drops_almost_same_text():
    a = "회사는 보험료 납입이 연체 중인 경우 14일 이상의 기간을 납입최고기간으로 정하여 이 계약을 해지합니다"
    b = a.replace("이 계약", "이 특약")  # 특약 사본: 몇 글자만 다름
    c = "계약자는 해지된 날부터 3년 이내에 부활을 청약할 수 있습니다"
    hits = [{"chunk_id": "a", "text": a}, {"chunk_id": "b", "text": b}, {"chunk_id": "c", "text": c}]
    assert [h["chunk_id"] for h in retrieve.near_dedupe_hits(hits, 0.9)] == ["a", "c"]
    assert [h["chunk_id"] for h in retrieve.dedupe_hits(hits)] == ["a", "b", "c"]  # 완전히 같은 글만 빼던 기존 동작


def test_search_near_dedupe_fills_k(tmp_path, monkeypatch):
    # 사본 두 개(a, b)를 1·2위로 → 빼지 않으면 Top-2가 사본끼리
    monkeypatch.setattr(retrieve, "rerank_scores", lambda m, q, texts: [1.0 if "납입" in t else 0.0 for t in texts])
    base = ("회사는 보험료 납입이 연체 중인 경우 14일 이상의 기간을 납입최고기간으로 정하여 계약자에게 서면으로 알리며 "
            "납입최고기간이 끝나는 날까지 보험료를 납입하지 않은 경우 납입최고기간이 끝나는 날의 다음 날 ")
    chunks = [{"chunk_id": "a", "text": base + "이 계약", "page": 1, "page_end": 1},
              {"chunk_id": "b", "text": base + "이 특약", "page": 2, "page_end": 2},
              {"chunk_id": "c", "text": "보험료 부활 청약 3년", "page": 3, "page_end": 3}]
    cfg = {"retriever": {"method": "rerank", "k": 2, "candidates": 3, "model": "fake", "first": {"method": "bm25"},
                         "near_dedupe": 0.9}}
    out = retrieve.search(cfg, chunks, ["보험료 납입 연체"])[0]
    assert len(out) == 2 and {"a", "b"} != {h["chunk_id"] for h in out}
