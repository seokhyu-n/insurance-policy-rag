"""1단계 파싱: 방법 이름 → 함수. 결과는 [{"page": int, "text": str}]"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_CACHE = ROOT / "baseline_pages.json"


def _pymupdf4llm() -> list[dict]:
    if PAGES_CACHE.exists():
        return json.loads(PAGES_CACHE.read_text(encoding="utf-8"))
    import baseline  # 파싱 로직 재사용 (__main__ 가드가 있어 import 안전)

    pages = baseline.parse_pdf()
    PAGES_CACHE.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


PAGES_DIR = ROOT / "data" / "pages"
N_PAGES = 294


def load_pages_json(path: Path) -> list[dict]:
    """다른 파서(run09: docling, markitdown)의 쪽 단위 결과. 별도 가상환경에서 tools/parse_pages.py로 만들어
    커밋한 파일을 읽는다 (본 venv에 그 파서를 설치하지 않아 torch 등이 바뀌지 않고, 어느 PC에서든 같은 결과)."""
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. venv-parsers에서 tools/parse_pages.py로 만드세요 (README 참고).")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if [r["page"] for r in rows] != list(range(1, N_PAGES + 1)):
        raise ValueError(f"{path}: 쪽 번호가 1~{N_PAGES} 순서대로가 아닙니다 ({len(rows)}쪽)")
    return rows


PARSERS = {
    "pymupdf4llm": _pymupdf4llm,
    "docling": lambda: load_pages_json(PAGES_DIR / "docling.json"),
    "markitdown": lambda: load_pages_json(PAGES_DIR / "markitdown.json"),
}


def parse(parser: str) -> list[dict]:
    if parser not in PARSERS:
        raise ValueError(f"알 수 없는 파서 {parser!r} (가능: {sorted(PARSERS)})")
    return PARSERS[parser]()
