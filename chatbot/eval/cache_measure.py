"""Prefix cache 측정 (선택 기법 2): 같은 대화를 몇 턴 돌려 단계별 cache 읽기/쓰기 토큰과 적중 비율을 본다.

  $env:CHATBOT_NO_DISK_CACHE 를 따로 켤 필요 없음(이 스크립트가 켠다: 디스크 캐시를 쓰면 API를 안 불러 측정이 안 됨)
  venv\\Scripts\\python.exe -m chatbot.eval.cache_measure --conv-id d01 --turns 3

- 적중 비율 = cache 읽은 토큰 / 전체 입력 토큰(cache 읽기 + cache 쓰기 + 캐시 밖 입력). 문서의 total_input_tokens 정의.
- '캐시가 없었다면' 비용 = 같은 토큰을 모두 일반 입력가로 냈을 때(읽기 0.1배·쓰기 1.25배 대신 1배). 실제로 캐시 없이 다시 돌리지 않고 계산한다.
- 결과: chatbot/eval/results/cache_measure.json (턴·단계별 원자료). 챗봇 서버를 끈 뒤 돌린다(GPU를 같이 쓰면 느리거나 죽음).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from chatbot.llm import CACHE_READ, CACHE_WRITE, _price

EVAL_DIR = Path(__file__).resolve().parent
OUT = EVAL_DIR / "results" / "cache_measure.json"
STEPS = ("rewrite", "classify", "tool_loop", "judge", "answer", "summary")
STEP_LABEL = {"rewrite": "② 재작성", "classify": "③ 분류", "tool_loop": "④ 검색 도구", "judge": "⑤ 판정",
              "answer": "⑥ 답변", "summary": "상담 요약"}


def total_input(s: dict) -> int:
    return s["input_tokens"] + s["cache_read_tokens"] + s["cache_write_tokens"]


def no_cache_cost(s: dict, model: str) -> float:
    """같은 토큰을 캐시 없이 냈을 때 비용(입력은 모두 일반가)."""
    pin, pout = _price(model)
    return (total_input(s) * pin + s["output_tokens"] * pout) / 1e6


def hit_rate(s: dict) -> float:
    t = total_input(s)
    return s["cache_read_tokens"] / t if t else 0.0


def step_table(turns: list[dict], models: dict[str, str]) -> str:
    """턴 × 단계 표: cache 읽기 / 쓰기 / 전체 입력, 적중 비율."""
    rows = ["| 턴 | 단계 | 모델 | cache 읽기 | cache 쓰기 | 전체 입력 | 적중 비율 |", "|---|---|---|---:|---:|---:|---:|"]
    for i, t in enumerate(turns, 1):
        for name in STEPS:
            s = t["steps"].get(name)
            if not s:
                continue
            rows.append(f"| {i} | {STEP_LABEL[name]} | {models[name].replace('claude-', '')} | {s['cache_read_tokens']:,} | "
                        f"{s['cache_write_tokens']:,} | {total_input(s):,} | {hit_rate(s):.0%} |")
    return "\n".join(rows)


def turn_table(turns: list[dict], models: dict[str, str]) -> str:
    """턴별 합계: 적중 비율, 실제 비용, 캐시 없었다면 비용, 걸린 시간."""
    rows = ["| 턴 | 적중 비율 | 실제 비용 | 캐시 없었다면 | 아낀 비율 | 시간(초) |", "|---|---:|---:|---:|---:|---:|"]
    for i, t in enumerate(turns, 1):
        read = sum(s["cache_read_tokens"] for s in t["steps"].values())
        tot = sum(total_input(s) for s in t["steps"].values())
        cost = sum(s["cost_usd"] for s in t["steps"].values())
        base = sum(no_cache_cost(s, models[n]) for n, s in t["steps"].items())
        label = "요약" if "summary" in t["steps"] else str(i)
        rows.append(f"| {label} | {read / tot if tot else 0:.0%} | ${cost:.4f} | ${base:.4f} | "
                    f"{1 - cost / base if base else 0:.0%} | {t['latency_s']} |")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-id", default="d01")
    ap.add_argument("--turns", type=int, default=3)
    args = ap.parse_args(argv)
    os.environ["CHATBOT_NO_DISK_CACHE"] = "1"  # 디스크 캐시를 쓰면 API를 안 불러 측정이 안 된다

    from chatbot.corpus import Corpus, get_contract, load_config
    from chatbot.pipeline import run_turn
    from chatbot.state import Session
    from chatbot.summary import summarize

    cfg = load_config()
    fast, main_model = cfg["models"]["fast"], cfg["models"]["answer"]
    models = {"rewrite": fast, "classify": fast, "judge": fast, "summary": fast, "tool_loop": main_model, "answer": main_model}
    conv = next(c for c in json.loads((EVAL_DIR / "conversations.json").read_text(encoding="utf-8")) if c["id"] == args.conv_id)
    corpus = Corpus.load(cfg)
    customer = get_contract(conv["customer_id"]) if conv.get("customer_id") else None
    session = Session(f"cache-{args.conv_id}", customer=customer)
    turns = []
    for t in conv["turns"][: args.turns]:
        r = run_turn(session, t["question"], corpus, cfg)
        turns.append({"question": t["question"], "standalone": r["standalone_question"], "status": r["status"],
                      "latency_s": r["latency_s"], "steps": r["steps"], "error": r["error"]})
        print(f"턴 {len(turns)}: {r['status']} {r['latency_s']}초 ${r['cost_usd']:.4f}", flush=True)
    out, u = summarize(session, fast)
    turns.append({"question": "(상담 종료 요약)", "standalone": "", "status": "summary", "latency_s": round(u.latency_s, 2),
                  "steps": {"summary": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                                        "cache_read_tokens": u.cache_read_tokens, "cache_write_tokens": u.cache_write_tokens,
                                        "cost_usd": round(u.cost_usd, 6), "latency_s": round(u.latency_s, 2),
                                        "disk_cached": u.cached}},
                  "error": None})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"conv_id": args.conv_id, "models": models, "turns": turns}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("\n" + step_table(turns, models) + "\n\n" + turn_table(turns, models))
    print(f"\n총비용 ${sum(s['cost_usd'] for t in turns for s in t['steps'].values()):.4f} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
