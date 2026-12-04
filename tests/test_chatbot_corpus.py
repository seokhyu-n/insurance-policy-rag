"""chatbot.corpus: 검색 코퍼스(대회 검색 재사용), 조항 이름, 가짜 고객 계약. 모델·API를 부르지 않는다."""

from pathlib import Path

import pytest

from chatbot import corpus as cc

ROOT = Path(__file__).resolve().parent.parent

PAGES = [
    {"page": 1, "text": "## 제3조(보험금의 지급사유)\n회사는 피보험자가 보험기간 중 치아우식증으로 크라운치료를 받은 경우 보험금을 지급합니다."},
    {"page": 2, "text": "### 제4조(보험금 지급에 관한 세부규정)\n① 동일한 치아에 대하여 두 번 이상 치료를 받은 경우 한 번만 지급합니다. 제3조(보험금의 지급사유)에 따릅니다."},
    {"page": 0, "text": "부칙 없는 머리말 쪽 글입니다. 어떤 조항 제목도 없습니다."},
    {"page": 3, "text": "제목 없이 앞 쪽 조항이 이어지는 글입니다."},
]


def _chunks():
    return [
        {"chunk_id": "c00000", "text": PAGES[2]["text"], "page": 0, "page_end": 0, "rider": None},
        {"chunk_id": "c00001", "text": PAGES[0]["text"][-40:], "page": 1, "page_end": 1, "rider": "크라운치료보장특약A10"},
        {"chunk_id": "c00002", "text": "① 동일한 치아에 대하여 두 번 이상 치료를 받은 경우", "page": 2, "page_end": 2,
         "rider": "크라운치료보장특약A10"},
        {"chunk_id": "c00003", "text": "치료를 받은 경우 한 번만 지급합니다. 제3조(보험금의 지급사유)에 따릅니다.", "page": 2,
         "page_end": 2, "rider": "크라운치료보장특약A10"},
        {"chunk_id": "c00004", "text": "다른 특약의 글입니다.", "page": 2, "page_end": 2, "rider": "보철치료보장특약A10"},
    ]


def _corpus():
    base = {"run_id": "base", "retriever": {"method": "rerank"}}
    esc = {"run_id": "esc", "retriever": {"method": "rerank"}}
    # 첫 쪽(머리말)을 맨 앞에 두지 않아도 쪽 번호로 찾아야 한다
    return cc.Corpus(base, esc, [PAGES[2], PAGES[0], PAGES[3], PAGES[1]], _chunks() + [
        {"chunk_id": "c00005", "text": PAGES[3]["text"], "page": 3, "page_end": 3, "rider": None}])


def test_clause_title_finds_nearest_preceding_heading():
    c = _corpus()
    assert c.clause_title("c00002") == "제4조(보험금 지급에 관한 세부규정)"
    assert c.clause_title("c00001") == "제3조(보험금의 지급사유)"


def test_clause_title_ignores_inline_reference():
    # c00003 본문에 "제3조(보험금의 지급사유)에 따릅니다"가 있어도 제목은 줄 머리의 제4조
    assert _corpus().clause_title("c00003") == "제4조(보험금 지급에 관한 세부규정)"


def test_clause_title_carries_over_from_previous_page():
    assert _corpus().clause_title("c00005") == "제4조(보험금 지급에 관한 세부규정)"


def test_clause_title_none_when_no_heading():
    assert _corpus().clause_title("c00000") is None


@pytest.fixture
def fake_search(monkeypatch):
    calls = []

    def search(config, chunks, questions):
        calls.append({"run_id": config["run_id"], "questions": list(questions), "n_chunks": len(chunks)})
        hit = {k: chunks[2][k] for k in ("chunk_id", "text", "page", "page_end")}
        return [[{**hit, "score": 1.5, "search_text": "x"}] for _ in questions]

    monkeypatch.setattr(cc, "rag_search", search)
    return calls


def test_search_adds_rider_prefix(fake_search):
    _corpus().search("입원비", rider="상해입원특약")
    assert fake_search[0]["questions"] == ["상해입원특약 입원비"]


def test_search_without_rider_keeps_query(fake_search):
    _corpus().search("입원비")
    assert fake_search[0]["questions"] == ["입원비"]


def test_search_escalate_uses_escalate_config(fake_search):
    c = _corpus()
    c.search("입원비")
    c.search("입원비", escalate=True)
    assert [x["run_id"] for x in fake_search] == ["base", "esc"]


def test_hits_have_clause_and_rider(fake_search):
    hits = _corpus().search("동일한 치아")
    assert set(hits[0]) == {"chunk_id", "text", "page", "page_end", "rider", "clause", "score"}
    assert hits[0]["rider"] == "크라운치료보장특약A10"
    assert hits[0]["clause"] == "제4조(보험금 지급에 관한 세부규정)"


def test_search_k_overrides_config(fake_search, monkeypatch):
    seen = {}

    def search(config, chunks, questions):
        seen["k"] = config["retriever"]["k"]
        return [[] for _ in questions]

    monkeypatch.setattr(cc, "rag_search", search)
    _corpus().search("x", k=3)
    assert seen["k"] == 3


def test_get_clause_merges_neighbors_same_rider():
    got = _corpus().get_clause("c00002")
    # 앞(c00001)·뒤(c00003)는 같은 특약이라 붙고, 겹친 글("치료를 받은 경우")은 한 번만
    assert "두 번 이상 치료를 받은 경우 한 번만 지급합니다" in got["text"]
    assert "크라운치료를 받은 경우" in got["text"]
    assert got["text"].endswith("에 따릅니다.")
    assert "다른 특약의 글" not in got["text"]
    assert (got["chunk_id"], got["page"], got["page_end"]) == ("c00002", 1, 2)
    assert got["clause"] == "제4조(보험금 지급에 관한 세부규정)"


def test_get_clause_unknown_chunk():
    with pytest.raises(KeyError):
        _corpus().get_clause("c99999")


def test_get_contract_known_and_unknown():
    c1 = cc.get_contract("C001")
    assert c1["id"] == "C001" and c1["riders"] and c1["contract_date"]
    assert cc.get_contract("X") is None


def test_contract_riders_are_real_rider_names():
    from rag.rider import rider_map

    if not (ROOT / "policy.pdf").exists():
        pytest.skip("policy.pdf 없음")
    names = {v for v in rider_map(ROOT / "policy.pdf").values() if v}
    for cid in ("C001", "C002", "C003"):
        assert set(cc.get_contract(cid)["riders"]) <= names


def test_load_config_paths_exist():
    cfg = cc.load_config()
    assert (ROOT / cfg["base_config"]).exists()
    if cfg.get("escalate_config"):  # v3부터 null(비상 재검색 끔)일 수 있다
        assert (ROOT / cfg["escalate_config"]).exists()
    assert cfg["max_tool_calls"] == 3 and cfg["recent_turns"] == 3
    assert set(cfg["models"]) == {"fast", "answer"}


def test_corpus_rejects_different_chunking():
    base = {"run_id": "a", "parser": "pymupdf4llm", "chunker": {"size": 500}, "retriever": {}}
    esc = {"run_id": "b", "parser": "pymupdf4llm", "chunker": {"size": 300}, "retriever": {}}
    with pytest.raises(ValueError):
        cc.check_same_chunks(base, esc)


def test_clause_title_real_heading_format():
    """실제 약관(pymupdf4llm)의 제목은 '###### 제3조  보험금의 지급사유'나 '제13조 특약의 성립'처럼 괄호가 없다."""
    pages = [{"page": 1, "text": "###### 제2관  보험금의 지급 \n\n###### 제3조  보험금의 지급사유 \n\n회사는 피보험자에게 "
                                 "다음 중 어느 하나의 사유가 발생한 경우에는 보험금을 지급합니다.\n\n제13조 특약의 성립 \n\n"
                                 "- ① 이 특약은 주계약을 체결할 때 이루어집니다.\n제5조에 따라 회사는 피보험자가 보험기간 중 치료를 받은 "
                                 "경우에 그 사실을 확인하고 보험금을 지급하며 이를 계약자에게 알립니다.\n이어지는 글"}]
    chunks = [{"chunk_id": "a", "text": "회사는 피보험자에게 다음 중", "page": 1, "page_end": 1},
              {"chunk_id": "b", "text": "- ① 이 특약은 주계약을", "page": 1, "page_end": 1},
              {"chunk_id": "c", "text": "이어지는 글", "page": 1, "page_end": 1}]
    c = cc.Corpus({}, {}, pages, chunks)
    assert c.clause_title("a") == "제3조(보험금의 지급사유)"
    assert c.clause_title("b") == "제13조(특약의 성립)"
    # 긴 본문 줄("제5조에 따라 …")은 제목이 아니다
    assert c.clause_title("c") == "제13조(특약의 성립)"


def test_escalate_config_does_not_save_llm_rerank(tmp_path, monkeypatch):
    """챗봇의 다시 검색(Opus 리랭킹)이 대회 재현용 저장 파일(data/llm_rerank/)에 챗봇 질문을 쓰면 안 된다."""
    from rag import llm_rerank

    saved = []
    monkeypatch.setattr(llm_rerank, "save_store", lambda *a, **k: saved.append(a))
    monkeypatch.setattr(llm_rerank, "_ask", lambda q, c, model, effort=None: [h["chunk_id"] for h in c][::-1])
    monkeypatch.setattr(llm_rerank, "_stores", {})
    monkeypatch.setattr(llm_rerank, "load_store", lambda name: {})
    cfg = {"model": "claude-opus-5-5", "top": 2, "save": False}
    pools = [[{"chunk_id": "a", "text": "x"}, {"chunk_id": "b", "text": "y"}]]
    out = llm_rerank.rerank_all(["챗봇 질문"], pools, cfg)
    assert [h["chunk_id"] for h in out[0]] == ["b", "a"] and saved == []


def test_corpus_load_turns_off_llm_rerank_save(monkeypatch):
    base = {"run_id": "b", "parser": "p", "chunker": {}, "retriever": {"method": "rerank"}}
    esc = {"run_id": "e", "parser": "p", "chunker": {}, "retriever": {"method": "rerank", "llm_rerank": {"model": "m"}}}
    monkeypatch.setattr(cc, "_read_run_config", lambda rel: base if rel == "B" else esc)
    monkeypatch.setattr("rag.parse.parse", lambda name: PAGES)
    monkeypatch.setattr("rag.run.make_chunks", lambda cfg, pages: _chunks())
    c = cc.Corpus.load({"base_config": "B", "escalate_config": "E"})
    assert c.escalate_config["retriever"]["llm_rerank"]["save"] is False


def test_corpus_load_without_escalate(monkeypatch):
    """v3: escalate_config가 null이면 비상 재검색 없이 base만으로 시작하고, escalate 검색은 오류."""
    base = {"run_id": "b", "parser": "p", "chunker": {"method": "clause"}, "retriever": {"method": "rerank"}}
    monkeypatch.setattr(cc, "_read_run_config", lambda rel: base)
    monkeypatch.setattr("rag.parse.parse", lambda name: PAGES)
    monkeypatch.setattr("rag.run.make_chunks", lambda cfg, pages: _chunks())
    c = cc.Corpus.load({"base_config": "B", "escalate_config": None})
    assert c.escalate_config is None and c.can_escalate is False
    with pytest.raises(ValueError):
        c.search("q", escalate=True)
