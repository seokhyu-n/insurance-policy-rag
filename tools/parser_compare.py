"""run09 파서 비교 보조: (1) 나란히 보기 HTML, (2) 파싱 손실 점검. 본 venv에서 실행한다.

    venv\\Scripts\\python.exe -m tools.parser_compare

- 나란히 보기: 강의 실습 1처럼 왼쪽에 원본 쪽 이미지, 오른쪽에 파서 3개의 결과. 쪽은 38·78쪽(강의) +
  pymupdf4llm 결과에 표(`|`)가 있는 쪽에서 seed 고정으로 고른다 → runs/run09/parser_compare.html
- 파싱 손실: 평가셋 v2 문항의 정답 근거(evidence_quote)가 파서 결과의 어느 한 쪽에 2-gram 70% 이상 남아 있는지 센다
  → runs/run09/parse_loss.json. 평가셋 근거는 pymupdf4llm 결과에서 뽑았으므로 그 파서에 유리할 수 있다.
"""

from __future__ import annotations

import base64
import html
import json
import random
from pathlib import Path

from rag.evaluate import bigram_coverage

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "run09"
NAMES = ["pymupdf4llm", "docling", "markitdown"]
LECTURE_PAGES = [38, 78]


def evidence_kept(evidence: str, pages: list[dict], threshold: float = 0.7) -> bool:
    """근거 2-gram의 threshold 이상이 어느 한 쪽에 들어 있으면 True (채점과 같은 기준)."""
    return any(bigram_coverage(evidence, p["text"]) >= threshold for p in pages)


def pick_pages(pages: list[dict], n: int = 6, seed: int = 0) -> list[int]:
    """강의 쪽(38·78) + 표가 있는 쪽에서 seed 고정으로 n-2개. 쪽 번호 오름차순."""
    tables = sorted(p["page"] for p in pages if "|" in p["text"] and p["page"] not in LECTURE_PAGES)
    return sorted(LECTURE_PAGES + random.Random(seed).sample(tables, n - len(LECTURE_PAGES)))


def parse_loss(parsed: dict[str, list[dict]], items: list[dict]) -> dict:
    out = {}
    for name, pages in parsed.items():
        missing = [it["id"] for it in items if not evidence_kept(it["evidence_quote"], pages)]
        out[name] = {"kept": len(items) - len(missing), "total": len(items), "missing": missing}
    return out


def page_image(page_no: int, dpi: int = 70) -> str:
    import pymupdf

    pix = pymupdf.open(ROOT / "policy.pdf")[page_no - 1].get_pixmap(dpi=dpi)
    return base64.b64encode(pix.tobytes("png")).decode()


def build_html(parsed: dict[str, list[dict]], pages: list[int]) -> str:
    totals = " · ".join(f"{n} {sum(len(p['text']) for p in parsed[n]):,}자" for n in parsed)
    sections = []
    for i, pg in enumerate(pages):
        cols = "".join(
            f"<div class=col><h3>{n} <small>{len(parsed[n][pg - 1]['text']):,}자</small></h3>"
            f"<pre>{html.escape(parsed[n][pg - 1]['text'])}</pre></div>" for n in parsed)
        sections.append(f"<section data-i={i} hidden><div class=row><div class=col><h3>원본 p.{pg}</h3>"
                        f"<img src='data:image/png;base64,{page_image(pg)}'></div>{cols}</div></section>")
    return f"""<!doctype html><meta charset=utf-8><title>파서 비교 run09</title>
<style>body{{font:14px sans-serif;margin:12px}}.row{{display:flex;gap:8px}}.col{{flex:1;min-width:0}}
img{{width:100%;border:1px solid #ccc}}pre{{white-space:pre-wrap;font-size:12px;background:#f6f6f6;padding:6px;max-height:85vh;overflow:auto}}</style>
<h2>파서 비교 (run09) <button onclick=go(-1)>◀</button> <span id=pg></span> <button onclick=go(1)>▶</button></h2>
<p>전체 글자 수: {totals}. 쪽: {pages}</p>{''.join(sections)}
<script>let i=0;const s=[...document.querySelectorAll('section')],P={pages};
function go(d){{s[i].hidden=true;i=(i+d+s.length)%s.length;s[i].hidden=false;pg.textContent=P[i]+'쪽 ('+(i+1)+'/'+s.length+')'}}go(0)</script>"""


def main() -> None:
    from rag.parse import parse

    parsed = {n: parse(n) for n in NAMES}
    items = json.loads((ROOT / "evalset" / "eval_set_v2.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    loss = parse_loss(parsed, items)
    (OUT / "parse_loss.json").write_text(json.dumps(loss, ensure_ascii=False, indent=1), encoding="utf-8")
    for n, r in loss.items():
        print(f"{n}: 근거가 남은 문항 {r['kept']}/{r['total']}, 빠진 문항 {r['missing']}")
    pages = pick_pages(parsed["pymupdf4llm"])
    (OUT / "parser_compare.html").write_text(build_html(parsed, pages), encoding="utf-8")
    print(f"나란히 보기: {OUT / 'parser_compare.html'} (쪽 {pages})")


if __name__ == "__main__":
    main()
