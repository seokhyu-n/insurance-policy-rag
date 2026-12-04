"""한 턴 처리: 강의자료 p.66의 8단계를 단계 함수로 이어 붙인다 (Decomposition · Chaining).

 ① 입력 정리   상태 요약 + 최근 N턴 (state.context_markdown)
 ② 질의 재작성 steps.rewrite
 ③ 의도 분류   steps.classify → 약관외면 답변 불가(out_of_scope), 아니고 ②의 필요한 정보가 없으면 되묻기(need_info). 둘 다 검색 없음
 ④ 약관 검색   llm.tool_loop: 답변 모델이 search_policy 등을 고르고 앱이 실행. 한 번도 안 부르면 앱이 한 번 검색
 ⑤ 근거 판정   steps.judge (0·1·2). 0점이고 escalate 설정이 있으면 한 번 더 검색해 다시 판정(v3부터 끔)
 ⑥⑦ 답변 생성 answer.generate (JSON Schema) → answer.validate_citations
 ⑧ 화면        app.py가 TurnResult를 그린다
어느 단계든 실패하면 그 턴은 status "error"로 돌려준다(서버는 멈추지 않는다).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from chatbot import prompts
from chatbot.answer import TOOLS, generate, make_executor, validate_citations
from chatbot.answer import _public as public_hit
from chatbot.highlight import attach as attach_highlights
from chatbot.llm import Usage, tool_loop
from chatbot.state import Session, context_markdown, merge_state
from chatbot.steps import classify, judge, rewrite

OUT_OF_SCOPE_MSG = "이 질문은 약관으로 확인할 수 있는 내용이 아니어서 안내할 수 없습니다. 약관의 보장·지급 조건·절차에 관한 질문을 해 주세요."


def _empty_answer(status: str, markdown: str = "", follow_up: str = "") -> dict:
    return {"answer_status": status, "conditions": [], "answer_markdown": markdown, "citations": [],
            "follow_up_question": follow_up, "customer_script": "", "state_update": {}}


def _step(steps: dict, name: str, u: Usage) -> None:
    """단계별 사용량(Prefix cache 측정용). 같은 단계가 두 번 돌면(재검색 후 다시 판정) 더한다."""
    s = steps.setdefault(name, {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                                "cost_usd": 0.0, "latency_s": 0.0, "disk_cached": True})
    s["input_tokens"] += u.input_tokens
    s["output_tokens"] += u.output_tokens
    s["cache_read_tokens"] += u.cache_read_tokens
    s["cache_write_tokens"] += u.cache_write_tokens
    s["cost_usd"] = round(s["cost_usd"] + u.cost_usd, 6)
    s["latency_s"] = round(s["latency_s"] + u.latency_s, 2)
    s["disk_cached"] = s["disk_cached"] and u.cached


def run_turn(session: Session, question: str, corpus, cfg: dict, log_dir: Path | None = None,
             on_event: Callable[[str, dict], None] | None = None) -> dict:
    """on_event(종류, 내용): 단계가 끝날 때마다 화면에 알린다(선택 기법 4, 단계 진행 표시).
    종류: rewrite → classify → search(검색 시작) → tool(도구 호출마다) → judge → answer(답변 작성 시작).
    알림이 실패해도(화면 연결 끊김 등) 턴은 계속한다."""

    def emit(kind: str, data: dict) -> None:
        if on_event:
            try:
                on_event(kind, data)
            except Exception:
                pass

    fast, main = cfg["models"]["fast"], cfg["models"]["answer"]
    n_recent = cfg.get("recent_turns", 3)
    t0 = time.perf_counter()
    usage = Usage()
    steps: dict[str, dict] = {}
    r: dict = {"question": question, "standalone_question": question, "intent": None, "judge": None, "hits": [],
               "escalated": False, "tool_calls": [], "error": None}
    ans = None
    try:
        # ② 질의 재작성
        rw, u = rewrite(session, question, fast, n_recent)
        usage += u
        _step(steps, "rewrite", u)
        standalone = rw["standalone_question"] or question
        r["standalone_question"] = standalone
        emit("rewrite", {"standalone_question": standalone, "missing_info": rw.get("missing_info", [])})
        # ③ 의도 분류 (되묻기보다 먼저: 약관 밖 질문에 "타사 상품명을 알려 주세요"처럼 되묻지 않게)
        intent, u = classify(standalone, fast)
        usage += u
        _step(steps, "classify", u)
        r["intent"] = intent
        emit("classify", {"intent": intent["intent"], "rider": intent.get("rider")})
        if intent["intent"] == "약관외":
            ans = _empty_answer("out_of_scope", OUT_OF_SCOPE_MSG)
        elif rw.get("missing_info"):
            ans = _empty_answer("need_info", follow_up=" / ".join(rw["missing_info"]) + "을(를) 알려 주세요.")
        else:
            # ④ 약관 검색 (Function calling)
            collected: dict[str, dict] = {}
            user = (f"{context_markdown(session, n_recent)}\n\n# 의도\n{intent['intent']} "
                    f"(특약: {intent.get('rider') or '지정 없음'})\n\n# 질문\n{standalone}")
            emit("search", {})
            run_tool = make_executor(corpus, collected)

            def execute(name: str, inp: dict) -> str:
                emit("tool", {"name": name, "input": inp})
                return run_tool(name, inp)

            calls, u = tool_loop(main, prompts.load("tool_loop"), user, TOOLS, execute,
                                 max_calls=cfg.get("max_tool_calls", 3))
            usage += u
            _step(steps, "tool_loop", u)
            r["tool_calls"] = calls
            if not collected:  # tool_choice가 auto라 호출이 보장되지 않는다
                for h in corpus.search(standalone, k=5, rider=intent.get("rider")):
                    collected[h["chunk_id"]] = h
            hits = list(collected.values())
            # ⑤ 근거 판정 (+ 0점이면 한 번 더 검색)
            jr, u = judge(standalone, hits, fast)
            usage += u
            _step(steps, "judge", u)
            if jr["score"] == 0 and getattr(corpus, "can_escalate", False):
                hits = corpus.search(standalone, k=5, rider=intent.get("rider"), escalate=True)
                r["escalated"] = True
                jr, u = judge(standalone, hits, fast)
                usage += u
                _step(steps, "judge", u)
            r["judge"], r["hits"] = jr, hits
            emit("judge", {"score": jr["score"], "n_hits": len(hits)})
            emit("answer", {})
            # ⑥⑦ 답변 생성 + 인용 검증
            ans, u = generate(session, standalone, intent, hits, jr, main, n_recent)
            usage += u
            _step(steps, "answer", u)
            ans = validate_citations(ans, hits)
    except Exception as e:  # LLM 오류·검색 오류 모두 그 턴의 error로
        r["error"] = f"{type(e).__name__}: {e}"
        ans = _empty_answer("error", "처리 중 오류가 났습니다. 잠시 후 다시 시도해 주세요.")

    r.update({
        "status": ans["answer_status"],
        "answer_markdown": ans.get("answer_markdown", ""),
        "conditions": ans.get("conditions", []),
        "citations": ans.get("citations", []),
        "dropped_citations": ans.get("dropped_citations", []),
        "follow_up_question": ans.get("follow_up_question", ""),
        "customer_script": ans.get("customer_script", ""),
        "hits": attach_highlights([public_hit(h) for h in r["hits"]], ans.get("citations", [])),  # 근거 하이라이트
        "cost_usd": round(usage.cost_usd, 6),
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "input_tokens": usage.input_tokens,
        "steps": steps,
        "latency_s": round(time.perf_counter() - t0, 2),
    })
    session.state = merge_state(session.state, ans.get("state_update") or {})
    session.turns.append({"question": question, "standalone": r["standalone_question"], "status": r["status"],
                          "answer_markdown": r["answer_markdown"] or r["follow_up_question"],
                          "citations": r["citations"]})
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(log_dir) / f"{session.id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return r
