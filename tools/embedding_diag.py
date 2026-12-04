"""run11 임베딩 비교 진단: 최종 점수와 별도로 임베딩 자체의 효과를 본다. 본 venv에서 실행한다.

    venv\\Scripts\\python.exe -m tools.embedding_diag

모델마다 (1) 벡터 검색만의 MRR@5 (특약 필터 포함, 질문 다시 쓰기 없음),
(2) 리랭커 앞 1차 검색 후보 안에 정답이 든 비율(후보 recall, run08b와 같은 하이브리드·다시 쓰기·특약 필터)을 잰다.
결과: runs/run11/embedding_diag.json. 채택 판단은 rag.run의 최종 점수로 한다.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from rag import retrieve
from rag.evaluate import is_correct, score
from rag.parse import parse
from rag.run import make_chunks

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-large", "BAAI/bge-m3", "nlpai-lab/KURE-v1"]


def first_stage_pool(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]:
    """rerank 설정의 1차 검색 후보(candidates개)를 1차 순위 그대로 돌려준다. 리랭커 점수를 모두 0으로 바꿔
    _rerank를 그대로 쓰므로 질문 다시 쓰기·특약 필터가 실제 Run과 같다."""
    cfg = copy.deepcopy(config)
    cfg["retriever"]["k"] = cfg["retriever"].get("candidates", 20)
    orig = retrieve.rerank_scores
    retrieve.rerank_scores = lambda model, q, texts: [0.0] * len(texts)
    try:
        return retrieve.search(cfg, chunks, questions)
    finally:
        retrieve.rerank_scores = orig


def main() -> None:
    base = json.loads((ROOT / "configs" / "run08b.json").read_text(encoding="utf-8"))
    items = json.loads((ROOT / "evalset" / "eval_set_v2.json").read_text(encoding="utf-8"))
    questions = [it["question"] for it in items]
    chunks = make_chunks(base, parse(base["parser"]))
    out = {}
    for m in MODELS:
        cfg = copy.deepcopy(base)
        cfg["embedder"] = m
        vec = {**cfg, "retriever": {"method": "vector", "k": 5, "rider_filter": True}}
        t0 = time.perf_counter()
        v = score(retrieve.search(vec, chunks, questions), items)
        sec = time.perf_counter() - t0
        pools = first_stage_pool(cfg, chunks, questions)
        recall = sum(any(is_correct(h, it) for h in p) for p, it in zip(pools, items)) / len(items)
        out[m] = {"vector_mrr@5": round(v["mrr@5"], 3), "vector_hit@1": round(v["hit@1"], 3), "vector_hit@5": round(v["hit@5"], 3),
                  "candidate_recall@20": round(recall, 3), "vector_seconds_incl_embedding": round(sec, 1)}
        print(m, out[m])
    dest = ROOT / "runs" / "run11"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "embedding_diag.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
