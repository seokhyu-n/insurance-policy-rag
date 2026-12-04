"""대회 Baseline 제출 파일 만들기 (가장 기본 구성)

  파싱   pymupdf4llm (OCR 끔), 쪽별 Markdown                        → baseline_pages.json
  청킹   RecursiveCharacterTextSplitter 500자 / 100자 겹침 (문서 전체를 이어 붙여 자르고, 위치로 쪽 번호 계산)
  검색   Chroma(baseline_db/, 코사인) + intfloat/multilingual-e5-small, Vector Top-5
         (e5 규칙: 문서 'passage: ', 질문 'query: ' 접두어)
  출력   submission.json         submission_template.json 의 각 질문 contexts 에 Top-5 청크 원문을 순위대로
         baseline_retrieval.json 질문별 Top-5 의 쪽 번호·유사도 (검토용)
         submit_check.html       질문별 Top-5 와 쪽 번호, 형식 검사 결과

실행
  venv\\Scripts\\python.exe baseline.py              # 캐시(파싱·DB)가 있으면 재사용
  venv\\Scripts\\python.exe baseline.py --rebuild    # 파싱·DB 다시 만들기
  venv\\Scripts\\python.exe baseline.py --check      # submission.json 형식 검사만
"""

from __future__ import annotations

import argparse
import bisect
import html
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "policy.pdf"
TEMPLATE = ROOT / "submission_template.json"
PAGES_CACHE = ROOT / "baseline_pages.json"
DB_DIR = ROOT / "baseline_db"
COLLECTION = "baseline"
SUBMISSION = ROOT / "submission.json"
RETRIEVAL = ROOT / "baseline_retrieval.json"
CHECK_HTML = ROOT / "submit_check.html"

MODEL_NAME = "intfloat/multilingual-e5-small"
CHUNK_SIZE, CHUNK_OVERLAP = 500, 100
TOP_K = 5
N_QUESTIONS = 250
MAX_CONTEXT_CHARS = 500
MAX_BYTES = 3 * 1024 * 1024


# ---------- 1. 파싱 ----------

def parse_pdf() -> list[dict]:
    import pymupdf4llm
    from pymupdf4llm.ocr import OCRMode

    t0 = time.perf_counter()
    pages = pymupdf4llm.to_markdown(str(PDF), page_chunks=True, use_ocr=OCRMode.NEVER, show_progress=False)
    rows = [{"page": p["metadata"]["page_number"], "text": p["text"]} for p in pages]
    print(f"파싱: {len(rows)}쪽, {sum(len(r['text']) for r in rows):,}자, {time.perf_counter() - t0:.1f}s")
    return rows


# ---------- 2. 청킹 ----------

def chunk(pages: list[dict]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    sep = "\n\n"
    starts, parts, pos = [], [], 0
    for p in pages:
        starts.append(pos)
        parts.append(p["text"])
        pos += len(p["text"]) + len(sep)
    text = sep.join(parts)
    page_at = lambda i: pages[bisect.bisect_right(starts, i) - 1]["page"]

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
    rows = []
    for d in splitter.create_documents([text]):
        s = d.metadata["start_index"]
        rows.append({"chunk_id": f"c{len(rows):05d}", "text": d.page_content,
                     "page": page_at(s), "page_end": page_at(s + len(d.page_content) - 1)})
    lens = [len(r["text"]) for r in rows]
    print(f"청킹: {len(rows)}개, 평균 {sum(lens) / len(lens):.0f}자, 최대 {max(lens)}자, 여러 쪽에 걸침 {sum(r['page'] != r['page_end'] for r in rows)}개")
    return rows


# ---------- 3. 임베딩·저장·검색 ----------

_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def build_db(chunks: list[dict]):
    import chromadb

    t0 = time.perf_counter()
    emb = model().encode([f"passage: {c['text']}" for c in chunks], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 1000):  # Chroma 한 번에 넣는 개수 제한 대비
        part = chunks[i:i + 1000]
        col.add(ids=[c["chunk_id"] for c in part], documents=[c["text"] for c in part],
                embeddings=emb[i:i + 1000].tolist(), metadatas=[{"page": c["page"], "page_end": c["page_end"]} for c in part])
    print(f"DB: {col.count()}개 저장 ({DB_DIR.name}/, {COLLECTION}, cosine), {time.perf_counter() - t0:.1f}s")
    return col


def open_db():
    import chromadb

    return chromadb.PersistentClient(path=str(DB_DIR)).get_collection(COLLECTION)


def search_all(col, questions: list[str]) -> list[list[dict]]:
    t0 = time.perf_counter()
    q = model().encode([f"query: {x}" for x in questions], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    res = col.query(query_embeddings=q.tolist(), n_results=TOP_K, include=["documents", "metadatas", "distances"])
    out = [[{"chunk_id": cid, "text": doc, "page": m["page"], "page_end": m["page_end"], "score": round(1 - dist, 4)}
            for cid, doc, m, dist in zip(res["ids"][i], res["documents"][i], res["metadatas"][i], res["distances"][i])]
           for i in range(len(questions))]
    print(f"검색: {len(questions)}문항 × Top-{TOP_K}, {time.perf_counter() - t0:.1f}s")
    return out


# ---------- 4. 형식 검사 ----------

def validate(path: Path = SUBMISSION, template_path: Path = TEMPLATE) -> list[tuple[str, bool, str]]:
    """(검사 항목, 통과 여부, 설명, 필수 여부) 목록. 필수가 아닌 항목은 실패해도 제출은 가능 (주의)"""
    checks = []
    add = lambda name, ok, detail="", required=True: checks.append((name, bool(ok), detail, required))
    size = path.stat().st_size
    add("파일 크기 3MB 이하", size <= MAX_BYTES, f"{size:,} bytes ({size / 1024 / 1024:.2f} MB)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # JSON 이 깨지면 나머지 검사는 의미 없음
        add("JSON 파싱", False, str(e))
        return checks
    add("JSON 파싱", True, "UTF-8 JSON")
    items = data.get("results") if isinstance(data, dict) else None
    add("최상위 형식 {\"results\": [...]}", isinstance(items, list), type(data).__name__)
    if not isinstance(items, list):
        return checks
    ids = [it.get("id") for it in items]
    expected = [f"q{i:03d}" for i in range(1, N_QUESTIONS + 1)]
    add(f"문항 수 {N_QUESTIONS}", len(items) == N_QUESTIONS, f"{len(items)}개")
    dup = sorted({i for i in ids if ids.count(i) > 1})
    add("id 중복 없음", not dup, ", ".join(map(str, dup[:10])) or "중복 0")
    missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected), key=str)
    add("id 가 q001~q250", not missing and not extra, f"없음 {missing[:5]} / 범위 밖 {extra[:5]}" if missing or extra else "q001~q250 모두 있음")
    add("id 순서 q001→q250", ids == expected, "템플릿 순서" if ids == expected else "순서 다름")
    bad_keys = [it.get("id") for it in items if set(it) != {"id", "question", "contexts"}]
    add("필드 id·question·contexts", not bad_keys, f"다른 필드 {bad_keys[:5]}" if bad_keys else "모두 3개 필드")
    tpl = {it["id"]: it["question"] for it in json.loads(template_path.read_text(encoding="utf-8"))["results"]}
    changed = [it.get("id") for it in items if tpl.get(it.get("id")) != it.get("question")]
    add("질문이 템플릿과 같음", not changed, f"다름 {changed[:5]}" if changed else "250개 일치")
    not5 = [it.get("id") for it in items if not isinstance(it.get("contexts"), list) or len(it["contexts"]) != TOP_K]
    add(f"contexts {TOP_K}개", not not5, f"{TOP_K}개가 아닌 문항 {not5[:5]}" if not5 else f"모두 {TOP_K}개")
    ctx = [(it.get("id"), c) for it in items for c in (it.get("contexts") or [])]
    not_str = [i for i, c in ctx if not isinstance(c, str)]
    add("contexts 가 문자열", not not_str, f"{not_str[:5]}" if not_str else "모두 문자열")
    too_long = sorted({i for i, c in ctx if isinstance(c, str) and len(c) > MAX_CONTEXT_CHARS})
    longest = max((len(c) for _, c in ctx if isinstance(c, str)), default=0)
    add(f"context {MAX_CONTEXT_CHARS}자 이하", not too_long, f"초과 문항 {too_long[:5]}" if too_long else f"최대 {longest}자")
    empty = sorted({i for i, c in ctx if isinstance(c, str) and not c.strip()})
    add("빈 context 없음", not empty, f"{empty[:5]}" if empty else "빈 것 0")
    dup_ctx = [it.get("id") for it in items if isinstance(it.get("contexts"), list) and len(set(it["contexts"])) != len(it["contexts"])]
    # 대회 규칙은 아님: 특약마다 같은 조항이 반복돼 원문이 같은 청크가 Top-5 에 두 번 들어간 경우 (한 칸 낭비)
    add("문항 안에서 같은 context 반복 없음 (권장)", not dup_ctx,
        f"{len(dup_ctx)}문항: {', '.join(dup_ctx[:8])}{' …' if len(dup_ctx) > 8 else ''}" if dup_ctx else "반복 0", required=False)
    return checks


def passed(checks) -> bool:
    return all(ok for _, ok, _, req in checks if req)


def print_checks(checks):
    for name, ok, detail, req in checks:
        print(f"  {'PASS' if ok else ('FAIL' if req else 'WARN')}  {name}  — {detail}")
    print("형식 검사:", "필수 항목 모두 통과" if passed(checks) else "필수 항목 실패 있음")


# ---------- 5. 검토 HTML ----------

def write_html(items: list[dict], retrieval: list[list[dict]], checks, info: dict):
    e = html.escape
    rows = []
    for it, hits in zip(items, retrieval):
        pages = " ".join(f'<span class="pg">p.{h["page"]}{"–" + str(h["page_end"]) if h["page_end"] != h["page"] else ""}</span>' for h in hits)
        ctx = "".join(
            f'<li><div class="meta"><b>{k + 1}위</b><span class="pg">p.{h["page"]}{"–" + str(h["page_end"]) if h["page_end"] != h["page"] else ""}</span>'
            f'<span class="sc">유사도 {h["score"]:.4f}</span><span class="muted">{len(h["text"])}자 · {h["chunk_id"]}</span></div><pre>{e(h["text"])}</pre></li>'
            for k, h in enumerate(hits))
        rows.append(f'<details class="q" data-s="{e(it["id"] + " " + it["question"]).lower()}"><summary><span class="id">{it["id"]}</span>'
                    f'<span class="qt">{e(it["question"])}</span><span class="pgs">{pages}</span><span class="top1">{hits[0]["score"]:.3f}</span></summary>'
                    f'<ol class="ctx">{ctx}</ol></details>')
    chk = "".join(f'<tr><td><span class="st {"ok" if ok else ("bad" if req else "warn")}">{"통과" if ok else ("실패" if req else "주의")}</span></td>'
                  f'<td>{e(n)}</td><td class="muted">{e(d)}</td></tr>' for n, ok, d, req in checks)
    all_ok = passed(checks)
    doc = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Baseline 제출 검토</title><style>
:root{{--bg:#f5f6f8;--panel:#fff;--fg:#1b2130;--muted:#667085;--line:#e2e5ea;--code:#f2f4f7;--acc:#2563c9;--ok:#067647;--okbg:#e7f6ec;--bad:#b42318;--badbg:#fdecea;--warn:#b54708;--warnbg:#fef4e6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111318;--panel:#1a1d24;--fg:#e6e9ef;--muted:#98a2b3;--line:#2d313a;--code:#22262e;--acc:#6ea0ff;--ok:#47cd89;--okbg:#10291c;--bad:#f97066;--badbg:#2f1515;--warn:#fdb022;--warnbg:#2e2310}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 system-ui,"Malgun Gothic",sans-serif}}
main{{max-width:1150px;margin:0 auto;padding:18px max(16px,env(safe-area-inset-left)) 40px}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 8px}} .muted{{color:var(--muted);font-size:12px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-top:12px}}
.banner{{font-weight:600;padding:8px 12px;border-radius:6px;margin-top:10px}} .banner.ok{{background:var(--okbg);color:var(--ok)}} .banner.bad{{background:var(--badbg);color:var(--bad)}}
.facts{{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;margin-top:6px}} .facts b{{font-variant-numeric:tabular-nums}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td{{border-bottom:1px solid var(--line);padding:5px 8px;vertical-align:top}}
.st{{font-size:11px;font-weight:600;border-radius:8px;padding:1px 8px}} .st.ok{{background:var(--okbg);color:var(--ok)}} .st.bad{{background:var(--badbg);color:var(--bad)}} .st.warn{{background:var(--warnbg);color:var(--warn)}}
.tools{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}}
input[type=search]{{flex:1;min-width:200px;font:inherit;padding:7px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}}
button{{font:inherit;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);cursor:pointer}}
details.q{{border-bottom:1px solid var(--line)}} details.q summary{{display:grid;grid-template-columns:3.5em minmax(0,1fr) auto 3.5em;gap:10px;align-items:baseline;padding:7px 4px;cursor:pointer;list-style:none}}
details.q summary::-webkit-details-marker{{display:none}} details.q[open] summary{{background:var(--code)}}
.id{{font-weight:600;font-variant-numeric:tabular-nums}} .qt{{min-width:0}} .pgs{{display:flex;gap:4px;flex-wrap:wrap;justify-content:flex-end}}
.pg{{font-size:11px;background:var(--code);border:1px solid var(--line);border-radius:6px;padding:0 5px;font-variant-numeric:tabular-nums;white-space:nowrap}}
.top1{{font-size:12px;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums}}
ol.ctx{{list-style:none;margin:0;padding:6px 0 12px}} ol.ctx li{{border:1px solid var(--line);border-radius:6px;margin:6px 0;overflow:hidden}}
.meta{{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:4px 8px;background:var(--code);font-size:12px}} .sc{{font-variant-numeric:tabular-nums}}
pre{{margin:0;padding:6px 10px 8px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 Consolas,"Malgun Gothic",monospace;max-height:16em;overflow:auto}}
@media (max-width:700px){{details.q summary{{grid-template-columns:3em minmax(0,1fr)}} .pgs,.top1{{grid-column:2}} .pgs{{justify-content:flex-start}}}}
</style></head><body><main>
<h1>Baseline 제출 검토</h1>
<div class="muted">pymupdf4llm(OCR 끔) → RecursiveCharacterTextSplitter {CHUNK_SIZE}자/{CHUNK_OVERLAP}자 겹침 → Chroma + {MODEL_NAME} → Vector Top-{TOP_K}</div>
<div class="banner {"ok" if all_ok else "bad"}">{"형식 검사 필수 항목 모두 통과 — submission.json 제출 가능" if all_ok else "형식 검사 실패 항목이 있습니다 — 아래 표를 확인하세요"}</div>
<div class="facts"><span>쪽 <b>{info["pages"]}</b></span><span>청크 <b>{info["chunks"]:,}</b></span><span>평균 청크 <b>{info["avg_chunk"]}</b>자</span>
<span>문항 <b>{len(items)}</b></span><span>파일 <b>{info["size_mb"]:.2f}</b> MB</span><span>Top-1 유사도 중앙값 <b>{info["median_top1"]:.3f}</b></span></div>
<section class="panel"><h2>형식 검사</h2><table>{chk}</table></section>
<section class="panel"><h2>질문별 Top-{TOP_K}</h2>
<div class="tools"><input type="search" id="find" placeholder="id 또는 질문 내용으로 찾기" aria-label="질문 찾기">
<button type="button" id="openAll">모두 펼치기</button><button type="button" id="closeAll">모두 접기</button><span class="muted" id="count"></span></div>
<div class="muted" style="margin-bottom:6px">각 줄: 질문 · Top-5 청크의 쪽 번호(순위 순) · Top-1 유사도. 누르면 청크 원문이 펼쳐집니다.</div>
<div id="list">{"".join(rows)}</div></section>
</main><script>
const qs=[...document.querySelectorAll('details.q')], find=document.getElementById('find'), count=document.getElementById('count');
function apply(){{const t=find.value.trim().toLowerCase();let n=0;qs.forEach(d=>{{const on=!t||d.dataset.s.includes(t);d.hidden=!on;if(on)n++;}});count.textContent=n+' / '+qs.length+'문항';}}
find.addEventListener('input',apply);
document.getElementById('openAll').onclick=()=>qs.forEach(d=>{{if(!d.hidden)d.open=true;}});
document.getElementById('closeAll').onclick=()=>qs.forEach(d=>d.open=false);
apply();
</script></body></html>"""
    CHECK_HTML.write_text(doc, encoding="utf-8")


# ---------- 실행 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="파싱·DB 를 다시 만든다")
    ap.add_argument("--check", action="store_true", help="submission.json 형식 검사만")
    args = ap.parse_args()
    if args.check:
        checks = validate()
        print_checks(checks)
        sys.exit(0 if passed(checks) else 1)

    if args.rebuild or not PAGES_CACHE.exists():
        pages = parse_pdf()
        PAGES_CACHE.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    else:
        pages = json.loads(PAGES_CACHE.read_text(encoding="utf-8"))
        print(f"파싱 캐시 사용: {PAGES_CACHE.name} ({len(pages)}쪽)")
    chunks = chunk(pages)
    col = None
    if not args.rebuild and DB_DIR.exists():
        try:
            col = open_db()
            if col.count() != len(chunks):
                col = None
            else:
                print(f"DB 재사용: {col.count()}개")
        except Exception:
            col = None
    if col is None:
        col = build_db(chunks)

    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    items = template["results"]
    retrieval = search_all(col, [it["question"] for it in items])
    submission = {"results": [{"id": it["id"], "question": it["question"], "contexts": [h["text"] for h in hits]}
                              for it, hits in zip(items, retrieval)]}
    SUBMISSION.write_text(json.dumps(submission, ensure_ascii=False, indent=1), encoding="utf-8")
    RETRIEVAL.write_text(json.dumps([{"id": it["id"], "top5": [{k: h[k] for k in ("chunk_id", "page", "page_end", "score")} for h in hits]}
                                     for it, hits in zip(items, retrieval)], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {SUBMISSION.name}, {RETRIEVAL.name}")

    checks = validate()
    print_checks(checks)
    top1 = sorted(h[0]["score"] for h in retrieval)
    info = {"pages": len(pages), "chunks": len(chunks), "avg_chunk": round(sum(len(c["text"]) for c in chunks) / len(chunks)),
            "size_mb": SUBMISSION.stat().st_size / 1024 / 1024, "median_top1": top1[len(top1) // 2]}
    write_html(items, retrieval, checks, info)
    print(f"저장: {CHECK_HTML.name}")


if __name__ == "__main__":
    main()
