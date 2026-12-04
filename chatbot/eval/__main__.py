"""멀티턴 평가 실행: 대화마다 새 상담을 열고 턴을 차례로 보내 채점한다.

  venv\\Scripts\\python.exe -m chatbot.eval --version v1 --note "처음 기준"
  (--limit 2 : 앞의 대화 2개만, 시험용)

결과: chatbot/eval/results/<version>.json (턴별 답·점수·비용 + 요약). 같은 버전 이름은 덮어쓰지 않는다(--force).
API 비용이 든다(답변 모델 턴당 약 $0.04 + 판정). 바꾼 것 하나마다 버전을 올려 비교한다(개선 히스토리).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from chatbot.corpus import Corpus, get_contract, load_config
from chatbot.eval.score import judge_answer, judge_rewrite, score_turn, summarize
from chatbot.pipeline import run_turn
from chatbot.state import Session

EVAL_DIR = Path(__file__).resolve().parent
RESULTS = EVAL_DIR / "results"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--conv", default=str(EVAL_DIR / "conversations.json"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out_path = RESULTS / f"{args.version}.json"
    if out_path.exists() and not args.force:
        print(f"{out_path}가 이미 있습니다. 다른 --version을 쓰거나 --force", file=sys.stderr)
        return 1
    convs = json.loads(Path(args.conv).read_text(encoding="utf-8"))
    if args.limit:
        convs = convs[: args.limit]
    cfg = load_config()
    judge_model = cfg["models"]["fast"]
    corpus = Corpus.load(cfg)
    rows, total_cost, t0 = [], 0.0, time.perf_counter()
    for c in convs:
        sess = Session(f"eval-{args.version}-{c['id']}", customer=get_contract(c["customer_id"]) if c.get("customer_id") else None)
        for i, t in enumerate(c["turns"], start=1):
            r = run_turn(sess, t["question"], corpus, cfg)
            s = score_turn(t, r)
            rw = judge_rewrite(r["standalone_question"], t["expected_standalone"], judge_model) if t.get("expected_standalone") else None
            qa = judge_answer(t, r, judge_model) if r["status"] != "error" else {"score": 0, "reason": r["error"]}
            row = {"conv": c["id"], "type": c.get("type", ""), "turn": i, "question": t["question"],
                   "expected_status": t["expected_status"], "status": r["status"],
                   "expected_standalone": t.get("expected_standalone", ""), "standalone": r["standalone_question"],
                   **s, "rewrite": rw and rw["score"], "rewrite_reason": rw and rw["reason"],
                   "quality": qa["score"], "quality_reason": qa["reason"],
                   "answer_markdown": r["answer_markdown"], "follow_up_question": r["follow_up_question"],
                   "citations": r["citations"], "escalated": r["escalated"], "judge": r["judge"],
                   "cost_usd": r["cost_usd"], "latency_s": r["latency_s"], "error": r["error"]}
            rows.append(row)
            total_cost += r["cost_usd"]
            print(f"{c['id']}-{i} [{r['status']:>12} / 기대 {t['expected_status']:>12}] hit5={s['hit5']} 인용={s['citation_ok']} "
                  f"재작성={row['rewrite']} 품질={row['quality']} {r['latency_s']}s ${r['cost_usd']:.3f}", flush=True)
    summary = summarize(rows)
    summary.update(cost_usd=round(total_cost, 4), avg_latency_s=round(sum(r["latency_s"] for r in rows) / max(len(rows), 1), 1),
                   minutes=round((time.perf_counter() - t0) / 60, 1))
    by_type = {}
    for typ in sorted({r["type"] for r in rows}):
        by_type[typ] = summarize([r for r in rows if r["type"] == typ])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"version": args.version, "note": args.note, "config": cfg, "summary": summary,
                                    "by_type": by_type, "turns": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n요약:", json.dumps(summary, ensure_ascii=False))
    print(f"저장: {out_path} (판정 비용은 cache/chatbot_llm에 캐시, 총비용에는 답변 파이프라인만 포함)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
