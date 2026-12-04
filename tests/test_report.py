import json

from rag.report import stage, write

EVID = "가나다라마바사아자차카타파하"  # 14자
ITEM = {"evidence_quote": EVID, "gold_pages": [3]}
PAGES = [{"page": 3, "text": "앞 문장. " + EVID + " 뒷 문장."}]


def ch(cid, text, page=3):
    return {"chunk_id": cid, "text": text, "page": page, "page_end": page}


def test_stage_parse_missing():
    item = {"evidence_quote": "약관에 없는 문장", "gold_pages": [3]}
    pages = [{"page": 3, "text": "전혀 다른 내용"}]
    assert stage(item, pages, chunks=[], candidates=[], top5=[]) == "parse_missing"


def test_stage_chunk_split():
    chunks = [ch("a", "앞 문장 가나다라마바사"), ch("b", "아자차카타파하 뒷 문장")]
    assert stage(ITEM, PAGES, chunks, candidates=chunks, top5=chunks) == "chunk_split"


def test_stage_ranked_out():
    good = ch("good", "앞 " + EVID + " 뒤")
    cands = [ch(f"x{i}", "무관한 내용 %d" % i, page=9) for i in range(6)] + [good]
    assert stage(ITEM, PAGES, [good], cands, cands[:5]) == "ranked_out"


def test_stage_not_in_candidates():
    good = ch("good", EVID)
    cands = [ch(f"x{i}", "무관한 내용 %d" % i, page=9) for i in range(50)]
    assert stage(ITEM, PAGES, [good] + cands, cands, cands[:5]) == "not_in_candidates"


def test_stage_ok():
    good = ch("good", EVID)
    assert stage(ITEM, PAGES, [good], [good], [good]) == "ok"


def test_write(tmp_path):
    items = [{"id": "q1", "type": "정의", "question": "질문 <b>", "evidence_quote": EVID, "gold_pages": [3]},
             {"id": "q2", "type": "절차", "question": "q2", "evidence_quote": EVID, "gold_pages": [3]}]
    good = ch("good", EVID)
    bad = ch("bad", "무관", page=9)
    results = [[bad, good], [bad]]
    m = write(tmp_path, items, results, ["ok", "ranked_out"], {"avg_search_sec": 0.12})
    assert m["n"] == 2 and m["hit@5"] == 0.5 and m["mrr@5"] == 0.25
    data = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    assert data["stage_counts"] == {"ok": 1, "parse_missing": 0, "chunk_split": 0, "not_in_candidates": 0,
                                    "ranked_out": 1}
    assert data["strict"]["n"] == 2 and "differs_from_strict" in data
    assert data["short_top5_passages"] == 3  # 모든 passage가 150자 미만
    assert data["by_type"]["정의"]["hit@1"] == 0.0
    assert data["items"][0]["first_hit_rank"] == 2 and data["items"][0]["stage"] == "ok"
    html = (tmp_path / "eval.html").read_text(encoding="utf-8")
    assert "&lt;b&gt;" in html and "ranked_out" in html


def test_write_strict_differs_from_main(tmp_path):
    item = {"id": "q1", "type": "t", "question": "q", "evidence_quote": EVID, "gold_pages": [3], "rider": None}
    hit = ch("far", EVID, page=120)  # 특약 미지정이라 주 점수는 정답, 엄격 점수는 오답
    m = write(tmp_path, [item], [[hit]], ["ok"], {})
    assert m["hit@1"] == 1.0 and m["strict"]["hit@1"] == 0.0 and m["differs_from_strict"] == ["q1"]
