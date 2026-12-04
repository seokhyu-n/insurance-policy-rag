"""Run 설정으로 LLM 리랭킹(Opus)을 몇 번 새로 부를지 센다 (run24a 비용 미리 세기용).

  venv\Scripts\python.exe tools/count_llm_calls.py configs/run24a.json

저장 파일에 없는 (질문, 후보) 조합만 센다. _ask를 가짜로 바꿔 API를 부르지 않는다(비용 0, 저장 파일도 안 바뀜)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import rag.embed, rag.retrieve
cfg = json.loads((ROOT / sys.argv[1]).read_text(encoding="utf-8"))
rag.embed._model(cfg["embedder"]); rag.retrieve._reranker(cfg["retriever"]["model"])
from rag import llm_rerank
calls = []
llm_rerank._ask = lambda q, c, model, effort=None: calls.append(len(c)) or None
llm_rerank.save_store = lambda *a, **k: None
from rag.parse import parse
from rag.run import make_chunks
from rag.retrieve import search
import baseline
pages = parse(cfg["parser"]); chunks = make_chunks(cfg, pages)
qs = [it["question"] for it in json.loads(baseline.TEMPLATE.read_text(encoding="utf-8"))["results"]]
n0 = len(calls); search(cfg, chunks, qs); contest = len(calls) - n0
ev = [it["question"] for it in json.loads((ROOT / "evalset/eval_set_v2.json").read_text(encoding="utf-8"))]
n1 = len(calls); search(cfg, chunks, ev); evc = len(calls) - n1
avg = sum(calls) / len(calls) if calls else 0
print(f"새 Opus 호출: 대회 {contest}, 평가셋 {evc}, 합계 {len(calls)} (호출당 후보 평균 {avg:.1f}개)")
