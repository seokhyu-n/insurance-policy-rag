"""설정 파일 하나로 파싱→청킹→임베딩→검색→제출 파일을 만든다.

  venv\\Scripts\\python.exe -m rag.run configs/run01.json [--eval evalset/eval_set_v1_1.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import baseline
from rag.chunk import chunk
from rag.parse import parse
from rag.report import STAGES, stage
from rag.report import write as report_write
from rag.retrieve import search
from rag.rider import rider_map, tag_chunks

ROOT = Path(__file__).resolve().parent.parent


def make_chunks(config: dict, pages: list[dict]) -> list[dict]:
    """설정대로 청킹한다. 특약 필터(retriever.rider_filter)나 특약 머리말(chunker.rider_header)을 쓰면
    PDF 목차로 청크마다 특약명을 붙인다(머리말은 검색용 search_text에만, 제출 text는 원문)."""
    c = config["chunker"]
    chunks = chunk(pages, c["method"], c["size"], c["overlap"])
    header = bool(c.get("rider_header"))
    if header or config["retriever"].get("rider_filter"):
        chunks = tag_chunks(chunks, rider_map(ROOT / "policy.pdf"), header=header)
    return chunks


def run(config: dict, out_root: Path | None = None) -> Path:
    out_dir = Path(out_root or ROOT / "runs") / config["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pages = parse(config["parser"])
    chunks = make_chunks(config, pages)
    lens = [len(x["text"]) for x in chunks]
    print(f"파싱·청킹: {len(pages)}쪽 → {len(chunks)}청크, 평균 {sum(lens) / len(lens):.0f}자, {time.perf_counter() - t0:.1f}s")

    items = json.loads(baseline.TEMPLATE.read_text(encoding="utf-8"))["results"]
    t1 = time.perf_counter()
    retrieval = search(config, chunks, [it["question"] for it in items])
    print(f"임베딩·검색: {len(items)}문항, {time.perf_counter() - t1:.1f}s")

    submission = {"results": [{"id": it["id"], "question": it["question"], "contexts": [h["text"] for h in hits]}
                              for it, hits in zip(items, retrieval)]}
    (out_dir / "submission.json").write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    ret = [{"id": it["id"], "hits": [{k: h[k] for k in ("chunk_id", "page", "page_end", "score")} for h in hits]}
           for it, hits in zip(items, retrieval)]
    (out_dir / "retrieval.json").write_text(json.dumps(ret, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out_dir / 'submission.json'}, retrieval.json (총 {time.perf_counter() - t0:.1f}s)")
    return out_dir


def run_eval(config: dict, eval_path: str, out_dir: Path) -> dict:
    """평가셋으로 검색을 다시 돌려 점수·실패 단계를 계산하고 eval.json/html을 쓴다."""
    items = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    items = items["items"] if isinstance(items, dict) and "items" in items else items
    pages = parse(config["parser"])
    chunks = make_chunks(config, pages)
    questions = [it["question"] for it in items]
    t0 = time.perf_counter()
    results = search(config, chunks, questions)
    avg = (time.perf_counter() - t0) / len(items)
    deep = copy.deepcopy(config)
    deep["retriever"]["k"] = 50
    candidates = search(deep, chunks, questions)
    stages = [stage(it, pages, chunks, cand, hits[:5]) for it, cand, hits in zip(items, candidates, results)]
    m = report_write(out_dir, items, results, stages, {"avg_search_sec": round(avg, 4)})
    counts = {s: stages.count(s) for s in STAGES}
    print(f"자체 평가 {m['n']}문항: MRR@5 {m['mrr@5']:.3f}, Hit@1 {m['hit@1']:.3f}, Hit@5 {m['hit@5']:.3f}, "
          f"검색 {avg:.3f}s/문항")
    sm = m["strict"]
    print(f"  엄격(모든 문항에 쪽 겹침): MRR@5 {sm['mrr@5']:.3f}, Hit@1 {sm['hit@1']:.3f}, Hit@5 {sm['hit@5']:.3f}; "
          f"순위가 다른 문항: {m['differs_from_strict']}")
    print(f"  Top-5 중 150자 미만 passage: {m['short_top5_passages']}개")
    print("실패 단계:", counts)
    print(f"저장: {out_dir / 'eval.json'}, eval.html")
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out-root", help="출력 루트 (기본: 저장소의 runs/)")
    ap.add_argument("--eval", help="평가셋 경로 (자체 평가 리포트 작성)")
    args = ap.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = run(config, args.out_root)
    checks = baseline.validate(out_dir / "submission.json", baseline.TEMPLATE)
    baseline.print_checks(checks)
    if args.eval:
        run_eval(config, args.eval, out_dir)
    return 0 if baseline.passed(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
