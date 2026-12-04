import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import baseline
from rag.chunk import chunk
from rag.parse import parse
from tests.needs import needs, needs_policy

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "run01.json"


def run_cli(out_root):
    r = subprocess.run([sys.executable, "-m", "rag.run", str(CONFIG), "--out-root", str(out_root)], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
    assert r.returncode == 0, r.stdout + r.stderr


@needs_policy
def test_recursive_chunks_match_baseline():
    pages = parse("pymupdf4llm")
    assert chunk(pages, "recursive", 500, 100) == baseline.chunk(pages)


@needs_policy
def test_chunks_within_500_chars():
    assert max(len(c["text"]) for c in chunk(parse("pymupdf4llm"), "recursive", 500, 100)) <= 500


def test_unknown_method_names_raise():
    with pytest.raises(ValueError):
        parse("nope")
    with pytest.raises(ValueError):
        chunk([], "nope", 500, 100)


@needs("submission_template.json", "submission.json")
@needs_policy
def test_run01_submission_valid_and_close_to_baseline(tmp_path):
    run_cli(tmp_path)
    SUBMISSION = tmp_path / "run01" / "submission.json"
    checks = baseline.validate(SUBMISSION, baseline.TEMPLATE)
    assert baseline.passed(checks), [c for c in checks if not c[1] and c[3]]
    new = json.loads(SUBMISSION.read_text(encoding="utf-8"))["results"]
    old = json.loads((ROOT / "submission.json").read_text(encoding="utf-8"))["results"]
    same = sum(a["contexts"][0] == b["contexts"][0] for a, b in zip(new, old))
    assert len(new) == len(old) == 250
    assert same >= 245, f"Top-1 일치 {same}/250"


@needs("submission_template.json")
@needs_policy
def test_run_is_deterministic(tmp_path):
    SUBMISSION = tmp_path / "run01" / "submission.json"
    run_cli(tmp_path)
    first = SUBMISSION.read_bytes()
    run_cli(tmp_path)
    assert SUBMISSION.read_bytes() == first


@pytest.mark.parametrize("k,expected", [(50, 50), (500, 60), (3, 3)])
def test_vector_search_honors_k(monkeypatch, k, expected):
    import numpy as np

    from rag import retrieve

    n = 60
    rng = np.random.default_rng(0)
    d = rng.normal(size=(n, 8)).astype("float32")
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    monkeypatch.setattr(retrieve, "embed_passages", lambda m, t: d)
    monkeypatch.setattr(retrieve, "embed_queries", lambda m, t: d[[7, 11]])
    chunks = [{"chunk_id": f"c{i:05d}", "text": f"t{i}", "page": 1, "page_end": 1} for i in range(n)]
    cfg = {"embedder": "x", "retriever": {"method": "vector", "k": k}}
    res = retrieve.search(cfg, chunks, ["a", "b"])
    assert [len(r) for r in res] == [expected, expected]
    assert [r[0]["chunk_id"] for r in res] == ["c00007", "c00011"]
    scores = [h["score"] for h in res[0]]
    assert scores == sorted(scores, reverse=True)
