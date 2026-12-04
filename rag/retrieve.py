"""4단계 검색: 방법 이름 → 함수. hit = {"chunk_id", "text", "page", "page_end", "score"}"""

from __future__ import annotations

import numpy as np

from rag.embed import embed_passages, embed_queries


def _st(c: dict) -> str:
    """검색에 쓰는 텍스트: 특약 머리말이 붙은 search_text가 있으면 그것, 없으면 원문."""
    return c.get("search_text", c["text"])


def _vector(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    k = config["retriever"]["k"]
    model = config["embedder"]
    d = embed_passages(model, [_st(c) for c in chunks])
    q = embed_queries(model, questions)
    scores = q @ d.T  # 정규화된 벡터의 내적 = 코사인
    out = []
    for row in scores:
        order = np.argsort(-row, kind="stable")[:k]  # 동점은 청크 순서(앞쪽)가 먼저
        out.append([_hit(chunks[i], float(row[i])) for i in order])
    return out


# ---------- BM25 (키워드 검색) ----------
# 수업 실습(search.py)과 같은 규칙: kiwipiepy 형태소 분석 후 내용어만 남긴다.
# 일반·고유명사, 수사, 숫자, 외국어, 한자, 어근, 동사·형용사 어간 (조사·어미·접사·기호 등은 버림)
CONTENT_TAGS = ("NNG", "NNP", "NR", "SN", "SL", "SH", "XR", "VV", "VA")
_kiwi = None


def tokenize(text: str) -> list[str]:
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi

        _kiwi = Kiwi()
    return [t.form.lower() for t in _kiwi.tokenize(text) if t.tag.split("-")[0] in CONTENT_TAGS]


def _rank(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, kind="stable")[:k]  # 동점은 청크 순서(앞쪽)가 먼저


def _hit(c: dict, score: float, nd: int = 4) -> dict:
    h = {"chunk_id": c["chunk_id"], "text": c["text"], "page": c["page"], "page_end": c["page_end"], "score": round(score, nd)}
    if "search_text" in c:
        h["search_text"] = c["search_text"]  # 리랭커가 같은 입력을 보도록
    return h


# BM25 색인 캐시 (12/2, 챗봇용): 질문 하나씩 검색하는 챗봇은 매번 830청크를 다시 토큰화해 약 3.4초가 들었다.
# 같은 청크 글(검색용 search_text) 목록이면 만든 색인을 다시 쓴다. 색인과 점수는 캐시 없을 때와 똑같다.
_bm25_cache: dict[str, object] = {}


def _bm25_index(chunks: list[dict]):
    import hashlib

    from rank_bm25 import BM25Okapi

    texts = [_st(c) for c in chunks]
    key = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()
    if key not in _bm25_cache:
        _bm25_cache[key] = BM25Okapi([tokenize(t) for t in texts])
    return _bm25_cache[key]


def _bm25_scores(chunks: list[dict], questions: list[str]) -> np.ndarray:
    bm = _bm25_index(chunks)
    return np.array([bm.get_scores(tokenize(q)) for q in questions])


def _bm25(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    k = config["retriever"]["k"]
    return [[_hit(chunks[i], float(row[i])) for i in _rank(row, k)] for row in _bm25_scores(chunks, questions)]


# ---------- 하이브리드: BM25 + 벡터를 RRF로 합치기 ----------
def _hybrid(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    """점수 = Σ 1/(rrf_k + 순위). 방식마다 상위 candidates개만 합친다. 점수는 버리고 순위만 쓴다.
    candidates는 k와 상관없이 고정이다. 그래야 실패 분석에서 k를 50으로 늘려도 실제 제출과 같은 순위가 나온다
    (합친 목록이 k보다 짧으면 그만큼만 돌려준다)."""
    r = config["retriever"]
    k, rrf_k = r["k"], r.get("rrf_k", 60)
    n = r.get("candidates", 20)
    d = embed_passages(config["embedder"], [_st(c) for c in chunks])
    vec = embed_queries(config["embedder"], questions) @ d.T
    bm = _bm25_scores(chunks, questions)
    out = []
    for vrow, brow in zip(vec, bm):
        fused: dict[int, float] = {}
        for order in (_rank(brow, n), _rank(vrow, n)):
            for rank, i in enumerate(order, start=1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1 / (rrf_k + rank)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:k]  # 동점은 청크 순서
        out.append([_hit(chunks[i], fused[i], 5) for i in top])
    return out


# ---------- 리랭킹: 1차 검색 후보를 cross-encoder로 다시 채점 ----------
_rerankers: dict = {}


def _reranker(name: str):
    if name not in _rerankers:
        from sentence_transformers import CrossEncoder

        _rerankers[name] = CrossEncoder(name, device=None, max_length=512)  # None: GPU 있으면 GPU
    return _rerankers[name]


def rerank_scores(model: str, question: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _reranker(model).predict([(question, t) for t in texts], batch_size=16, show_progress_bar=False)]


def _rerank(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    """1차 검색(retriever.first, 예: 하이브리드)으로 후보 candidates개를 뽑고, 리랭커 점수 순으로 다시 정렬한다.
    후보 수는 k와 상관없이 고정이라 k를 늘려도 앞부분 순위가 같다(실패 분석용)."""
    from rag.rewrite import first_stage_queries

    r = config["retriever"]
    k, n = r["k"], r.get("candidates", 20)
    llm_cfg = r.get("llm_rerank")
    # 후보 전체를 점수순으로 남겨 두고 마지막에 k개로 자른다 (LLM 리랭킹·같은 글 빼기가 k보다 많은 후보를 쓰므로)
    keep = n
    first = {**config, "retriever": {**r["first"], "k": n}}
    # 질문 다시 쓰기(retriever.rewrite): 1차 검색에만 다시 쓴 검색어를 쓰고, 리랭커는 원래 질문으로 채점한다
    pools = search(first, chunks, first_stage_queries(questions, r.get("rewrite")))
    if (r.get("rewrite") or {}).get("also_original"):
        # run14 (Multi-query): 원래 질문으로도 1차 검색해 후보를 더한다. 바꾼 검색어의 후보는 그대로 두고,
        # 원래 질문만 찾은 문단을 뒤에 붙인다(최대 candidates × 2개). 순위는 리랭커가 정한다.
        extra = search(first, chunks, questions)
        pools = [p + [h for h in e if h["chunk_id"] not in {x["chunk_id"] for x in p}] for p, e in zip(pools, extra)]
    if r.get("hyde"):
        # run19 (HyDE): LLM이 지은 가상 약관 문장으로도 1차 검색해, 지금 후보에 없는 문단만 뒤에 붙인다
        from rag.hyde import hyde_texts

        extra = search(first, chunks, hyde_texts(questions, r["hyde"]))
        hyde_lists = extra
        pools = [p + [h for h in e if h["chunk_id"] not in {x["chunk_id"] for x in p}] for p, e in zip(pools, extra)]
    inject = (llm_cfg or {}).get("inject")
    if inject and not r.get("hyde"):
        raise ValueError("llm_rerank.inject에는 retriever.hyde가 필요합니다")
    out, tops = [], []
    for qi, (q, pool) in enumerate(zip(questions, pools)):
        scores = rerank_scores(r["model"], q, [h.get("search_text", h["text"]) for h in pool])
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))  # 동점은 1차 순위가 먼저
        ranked = [{**pool[j], "score": round(scores[j], 4)} for j in order]
        top = llm_cfg.get("top", 10) if llm_cfg else 0
        if inject:
            # run24: HyDE 검색 상위 inject["n"]개 중 bge 상위 top개에 없는 문단을 LLM 후보 끝에 더한다.
            # bge가 11위 밑으로 밀어 LLM이 못 보던, 다른 검색 방식이 강하게 고른 문단을 LLM에게도 보여 준다.
            head = {h["chunk_id"] for h in ranked[:top]}
            add = [h["chunk_id"] for h in hyde_lists[qi][:inject["n"]] if h["chunk_id"] not in head]
            ranked = ranked[:top] + [h for h in ranked if h["chunk_id"] in add] + [h for h in ranked[top:] if h["chunk_id"] not in add]
            top += len(add)
        tops.append(top)
        out.append(ranked[:max(keep, top)])
    if llm_cfg:  # run12: bge 상위 후보를 LLM이 한 번 더 순서 매김 (rag.llm_rerank)
        from rag.llm_rerank import keep_top, merge_rrf, rerank_all

        llm_out = rerank_all(questions, out, llm_cfg, tops=tops if inject else None)
        if llm_cfg.get("merge") == "rrf":  # run12b: LLM 순서와 bge 순서를 같은 비중으로 합침
            llm_out = [merge_rrf(lo, base) for lo, base in zip(llm_out, out)]
        if llm_cfg.get("keep"):  # run12d: LLM 앞 keep개만 지키고 나머지는 bge 순서
            llm_out = [keep_top(lo, base, llm_cfg["keep"]) for lo, base in zip(llm_out, out)]
        out = llm_out
    if r.get("dedupe"):  # run12b: Top-k에 같은 글이 두 번 나오지 않게
        out = [dedupe_hits(hits) for hits in out]
    if r.get("near_dedupe"):  # run22: 특약마다 반복되는 거의 같은 조항 사본을 빼고 다음 후보를 올린다
        out = [near_dedupe_hits(hits, r["near_dedupe"]) for hits in out]
    return [hits[:k] for hits in out]


def near_dedupe_hits(hits: list[dict], threshold: float = 0.9) -> list[dict]:
    """앞 순위 문단과 글자(2-gram)가 threshold 이상 겹치는 문단을 뺀다(짧은 쪽 기준).
    "이 계약"/"이 특약"처럼 몇 글자만 다른 사본이 Top-5를 나눠 갖는 것을 막는다. 순서는 그대로."""
    from rag.evaluate import _bigrams, normalize

    kept: list[tuple[dict, set]] = []
    for h in hits:
        g = _bigrams(normalize(h["text"]))
        if not any(g and kg and len(g & kg) / min(len(g), len(kg)) >= threshold for _, kg in kept):
            kept.append((h, g))
    return [h for h, _ in kept]


def dedupe_hits(hits: list[dict]) -> list[dict]:
    """글(text)이 앞의 것과 똑같은 문단을 뺀다. 약관에는 같은 조항이 여러 특약에 반복돼
    Top-5 자리를 두 번 차지하는 경우가 있다(run09 관찰). 순서는 그대로."""
    seen: set[str] = set()
    out = []
    for h in hits:
        if h["text"] not in seen:
            seen.add(h["text"])
            out.append(h)
    return out


RETRIEVERS = {"vector": _vector, "bm25": _bm25, "hybrid": _hybrid, "rerank": _rerank}


def search(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    method = config["retriever"]["method"]
    if method not in RETRIEVERS:
        raise ValueError(f"알 수 없는 검색 방법 {method!r} (가능: {sorted(RETRIEVERS)})")
    if config["retriever"].get("rider_filter"):
        return _rider_filtered(config, chunks, questions)
    return RETRIEVERS[method](config, chunks, questions)


def _rider_filtered(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    """특약 필터: 질문이 특약 하나를 지정하면 그 특약 쪽의 청크 안에서만 검색한다(대회 규칙: 그 특약 조항만 정답).
    지정하지 않은 질문은 전체에서 검색한다. 청크에 rider가 붙어 있어야 한다(rag.rider.tag_chunks)."""
    from rag.rider import detect_rider

    if any("rider" not in c for c in chunks):
        raise ValueError("rider_filter에는 특약이 붙은 청크가 필요합니다 (chunker.rider_tags 또는 rag.rider.tag_chunks)")
    inner = {**config, "retriever": {k: v for k, v in config["retriever"].items() if k != "rider_filter"}}
    names = sorted({c["rider"] for c in chunks if c["rider"]})
    groups: dict[str | None, list[int]] = {}
    for i, q in enumerate(questions):
        rider = detect_rider(q, names)
        if rider and not any(c["rider"] == rider for c in chunks):
            rider = None
        groups.setdefault(rider, []).append(i)
    out: list[list[dict]] = [[] for _ in questions]
    for rider, idx in groups.items():
        pool = chunks if rider is None else [c for c in chunks if c["rider"] == rider]
        for i, hits in zip(idx, search(inner, pool, [questions[i] for i in idx])):
            out[i] = hits
    return out
