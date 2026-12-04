import json

import pytest

from rag import parse


def _write(path, pages):
    path.write_text(json.dumps([{"page": p, "text": f"쪽 {p}"} for p in pages], ensure_ascii=False), encoding="utf-8")
    return path


def test_load_pages_json_ok(tmp_path):
    rows = parse.load_pages_json(_write(tmp_path / "x.json", range(1, 295)))
    assert len(rows) == 294 and rows[0]["page"] == 1


def test_load_pages_json_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="tools/parse_pages.py"):
        parse.load_pages_json(tmp_path / "없음.json")


@pytest.mark.parametrize("pages", [range(1, 294), [1, 1, *range(3, 295)]])
def test_load_pages_json_bad_pages(tmp_path, pages):
    with pytest.raises(ValueError):
        parse.load_pages_json(_write(tmp_path / "x.json", pages))


def test_parsers_registered():
    assert {"pymupdf4llm", "docling", "markitdown"} <= set(parse.PARSERS)
