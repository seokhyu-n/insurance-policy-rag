"""자체 평가 리포트: 실패 단계 판정과 eval.json / eval.html 작성."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

from rag.evaluate import bigram_coverage, is_correct, score

SHORT_PASSAGE = 150  # 대회는 150자 미만 passage에 감점
STAGES = ["ok", "parse_missing", "chunk_split", "not_in_candidates", "ranked_out"]


def stage(item: dict, pages: list[dict], chunks: list[dict], candidates: list[dict], top5: list[dict]) -> str:
    if any(is_correct(h, item) for h in top5):
        return "ok"
    gold = set(item["gold_pages"])
    gold_text = " ".join(p["text"] for p in pages if p["page"] in gold)
    if bigram_coverage(item["evidence_quote"], gold_text) < 0.7:
        return "parse_missing"
    if not any(is_correct(c, item) for c in chunks):
        return "chunk_split"
    if not any(is_correct(c, item) for c in candidates):
        return "not_in_candidates"
    return "ranked_out"


def _metrics(items: list, results: list, strict: bool = False) -> dict:
    s = score(results, items, strict=strict)
    return {k: s[k] for k in ("n", "mrr@5", "hit@1", "hit@5")} | {"first_hit_rank": s["first_hit_rank"]}


def write(run_dir: Path, items: list, results: list, stages: list, timing: dict) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    overall = _metrics(items, results)
    ranks = overall.pop("first_hit_rank")
    strict_m = _metrics(items, results, strict=True)  # 모든 문항에 쪽 겹침을 적용한 예전 규칙
    strict_ranks = strict_m.pop("first_hit_rank")
    differs = [it["id"] for it, a, b in zip(items, ranks, strict_ranks) if (a is None) != (b is None) or a != b]
    short_top5 = sum(1 for hits in results for h in hits[:5] if len(h["text"]) < SHORT_PASSAGE)
    by_type = {}
    for t in sorted({it.get("type", "") for it in items}):
        idx = [i for i, it in enumerate(items) if it.get("type", "") == t]
        m = _metrics([items[i] for i in idx], [results[i] for i in idx])
        by_type[t] = {k: m[k] for k in ("n", "mrr@5", "hit@1", "hit@5")}
    counts = Counter(stages)
    stage_counts = {s: counts[s] for s in STAGES}  # 0건인 단계도 포함
    rows = [{"id": it["id"], "type": it.get("type", ""), "first_hit_rank": r,
             "strict_first_hit_rank": sr, "stage": st,
             "top5_pages": [h["page"] for h in hits[:5]]}
            for it, hits, r, sr, st in zip(items, results, ranks, strict_ranks, stages)]
    data = {"overall": overall, "strict": strict_m, "differs_from_strict": differs, "short_top5_passages": short_top5,
            "by_type": by_type, "stage_counts": stage_counts, "timing": timing, "items": rows}
    (run_dir / "eval.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "eval.html").write_text(_html(run_dir.name, items, results, ranks, stages, data), encoding="utf-8")
    return {**overall, "strict": strict_m, "differs_from_strict": differs, "short_top5_passages": short_top5}


def _html(title: str, items, results, ranks, stages, data) -> str:
    e = html.escape
    o = data["overall"]
    sm = data["strict"]
    type_rows = "".join(f"<tr><td>{e(t)}</td><td>{m['n']}</td><td>{m['mrr@5']:.3f}</td><td>{m['hit@1']:.3f}</td>"
                        f"<td>{m['hit@5']:.3f}</td></tr>" for t, m in data["by_type"].items())
    stage_rows = "".join(f"<tr><td>{e(s)}</td><td>{n}</td></tr>" for s, n in data["stage_counts"].items())
    sec = data["timing"].get("avg_search_sec")
    sec_txt = f"{sec:.3f}" if isinstance(sec, (int, float)) else "-"
    blocks = []
    for it, hits, r, st in zip(items, results, ranks, stages):
        hit_html = "".join(
            f"<li class='{'good' if is_correct(h, it) else 'bad'}'><b>p.{h['page']}"
            f"{'-' + str(h['page_end']) if h.get('page_end') not in (None, h['page']) else ''}</b> "
            f"{'정답' if is_correct(h, it) else '오답'}<br>{e(h['text'][:400])}</li>" for h in hits[:5])
        blocks.append(
            f"<details class='st-{st}'><summary>{e(it['id'])} [{e(it.get('type', ''))}] "
            f"순위 {r or '-'} · {st} — {e(it['question'])}</summary>"
            f"<p><b>정답 쪽</b>: {e(str(it['gold_pages']))}</p><p><b>근거</b>: {e(it['evidence_quote'])}</p>"
            f"<ol>{hit_html}</ol></details>")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>{e(title)} 자체 평가</title>
<style>
:root{{color-scheme:light dark;--bg:#fff;--fg:#1a1a1a;--line:#ccc;--good:#e6f4ea;--bad:#fdecea}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16181c;--fg:#e8e8e8;--line:#444;--good:#1e3a2a;--bad:#43211f}}}}
body{{background:var(--bg);color:var(--fg);font-family:sans-serif;max-width:960px;margin:1rem auto;padding:0 1rem}}
table{{border-collapse:collapse;margin:.5rem 0}}td,th{{border:1px solid var(--line);padding:.25rem .6rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}details{{border:1px solid var(--line);margin:.3rem 0;padding:.3rem .6rem}}
li.good{{background:var(--good)}}li.bad{{background:var(--bad)}}li{{margin:.3rem 0;padding:.2rem;white-space:pre-wrap}}
</style></head><body><h1>{e(title)} 자체 평가</h1>
<table><tr><th>문항</th><th>MRR@5</th><th>Hit@1</th><th>Hit@5</th><th>검색 s/문항</th></tr>
<tr><td>{o['n']}</td><td>{o['mrr@5']:.3f}</td><td>{o['hit@1']:.3f}</td><td>{o['hit@5']:.3f}</td><td>{sec_txt}</td></tr>
<tr><td>엄격({sm['n']}, 쪽 겹침 전체 적용)</td><td>{sm['mrr@5']:.3f}</td><td>{sm['hit@1']:.3f}</td><td>{sm['hit@5']:.3f}</td><td></td></tr></table>
<p>주 점수: 특약 지정 문항만 쪽 겹침 적용(리더보드 방식). 엄격 점수와 순위가 다른 문항: {e(', '.join(data['differs_from_strict']) or '없음')}.
Top-5 passage 중 150자 미만: {data['short_top5_passages']}개</p>
<h2>실패 단계별 문항 수</h2><table><tr><th>단계</th><th>문항</th></tr>{stage_rows}</table>
<h2>유형별</h2><table><tr><th>유형</th><th>n</th><th>MRR@5</th><th>Hit@1</th><th>Hit@5</th></tr>{type_rows}</table>
<h2>문항별</h2>{''.join(blocks)}</body></html>"""
