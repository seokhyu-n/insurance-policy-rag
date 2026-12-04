"""run09 파서 비교: policy.pdf를 Docling 또는 MarkItDown으로 쪽마다 Markdown으로 바꿔 data/pages/<파서>.json에 저장한다.

본 venv가 아니라 별도 가상환경에서 실행한다 (Docling이 torch 등을 함께 설치해 본 venv를 바꾸지 않도록):
    venv-parsers\\Scripts\\python.exe tools/parse_pages.py docling
    venv-parsers\\Scripts\\python.exe tools/parse_pages.py markitdown

- 강의 실습 1과 같이 OCR·비전 모델 없이 기본 파이프라인을 쓴다.
- docling: 문서 전체를 한 번 변환한 뒤 export_to_markdown(page_no=쪽)으로 쪽마다 내보낸다.
- markitdown: 쪽 구분 기능이 없어서, pymupdf로 PDF를 1쪽짜리로 나눠 쪽마다 변환한다.
결과 형식은 baseline_pages.json과 같은 [{"page": int, "text": str}] (1~294쪽). rag/parse.py가 이 파일을 읽는다.
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "policy.pdf"
OUT_DIR = ROOT / "data" / "pages"


def parse_docling() -> list[dict]:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # 기본값은 True. 강의 실습과 같이 OCR 끔
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    doc = conv.convert(str(PDF)).document
    n = len(doc.pages)
    return [{"page": p, "text": doc.export_to_markdown(page_no=p)} for p in range(1, n + 1)]


def parse_markitdown() -> list[dict]:
    import pymupdf
    from markitdown import MarkItDown, StreamInfo

    md = MarkItDown()
    src = pymupdf.open(PDF)
    rows = []
    for i in range(src.page_count):
        one = pymupdf.open()
        one.insert_pdf(src, from_page=i, to_page=i)
        res = md.convert(io.BytesIO(one.tobytes()), stream_info=StreamInfo(extension=".pdf"))
        rows.append({"page": i + 1, "text": res.text_content})
    return rows


PARSERS = {"docling": parse_docling, "markitdown": parse_markitdown}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PARSERS:
        sys.exit(f"사용법: tools/parse_pages.py {{{'|'.join(PARSERS)}}}")
    t0 = time.perf_counter()
    rows = PARSERS[name]()
    sec = time.perf_counter() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    empty = sum(1 for r in rows if not r["text"].strip())
    print(f"{name}: {len(rows)}쪽, {sum(len(r['text']) for r in rows):,}자, 빈 쪽 {empty}개, {sec:.0f}s → {out}")


if __name__ == "__main__":
    main()
