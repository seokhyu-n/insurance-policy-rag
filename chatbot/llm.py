"""챗봇용 Anthropic 호출: 구조화 출력(call_json), 도구 루프(tool_loop), 비용·cache 토큰 기록.

- rag/llm.py(대회용)와 따로 둔다. 키는 같은 방법(rag.llm._api_key: 환경변수 또는 .env)으로 읽는다.
- system은 cache_control을 붙인 블록으로 보내 고정 프롬프트가 Prefix cache에 걸리게 한다.
- Sonnet 5.5·Haiku 5.5는 tool_choice any/tool과 thinking disabled를 받지 않으므로 보내지 않는다(auto만).
- call_json은 디스크 캐시(cache/chatbot_llm/)를 쓴다: 평가를 다시 돌릴 때 바뀌지 않은 단계는 돈이 들지 않는다.
  도구 루프는 검색 결과에 따라 대화가 달라지므로 캐시하지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache" / "chatbot_llm"

# 100만 토큰당 달러 (입력, 출력). cache 읽기는 입력가 0.1배, 쓰기는 1.25배
PRICES = {"haiku": (0.10, 0.50), "sonnet": (2.0, 10.0), "opus": (4.0, 20.0)}
CACHE_READ, CACHE_WRITE = 0.1, 1.25
TOOL_LOOP_MAX_TOKENS = 4096
MAX_ROUNDS = 6  # 도구 루프 왕복 상한(호출 상한과 별개의 안전장치)


class LLMError(RuntimeError):
    """API 오류·응답 잘림·거절. 파이프라인은 이걸 잡아 그 턴을 error 상태로 돌려준다."""


@dataclass
class Usage:
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.cost_usd + o.cost_usd, self.input_tokens + o.input_tokens,
                     self.output_tokens + o.output_tokens, self.cache_read_tokens + o.cache_read_tokens,
                     self.cache_write_tokens + o.cache_write_tokens, self.latency_s + o.latency_s,
                     self.cached and o.cached)


_client_override = None


def set_client(client) -> None:
    """테스트용 가짜 클라이언트 주입. None이면 실제 Anthropic 클라이언트."""
    global _client_override
    _client_override = client


def _client():
    if _client_override is not None:
        return _client_override
    import anthropic

    from rag.llm import _api_key

    return anthropic.Anthropic(api_key=_api_key())


def _price(model: str) -> tuple[float, float]:
    return next((p for k, p in PRICES.items() if k in model), PRICES["sonnet"])


def make_usage(model: str, u, latency_s: float) -> Usage:
    pin, pout = _price(model)
    i, o = u.input_tokens, u.output_tokens
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    cost = (i * pin + o * pout + cr * pin * CACHE_READ + cw * pin * CACHE_WRITE) / 1e6
    return Usage(cost, i, o, cr, cw, latency_s, False)


def _system(text: str) -> list[dict]:
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def _create(**kw):
    t = time.perf_counter()
    try:
        resp = _client().messages.create(**kw)
    except Exception as e:  # SDK가 이미 재시도함(429·5xx·연결 오류)
        raise LLMError(f"Anthropic API 호출 실패: {type(e).__name__}: {e}") from e
    if resp.stop_reason == "max_tokens":
        raise LLMError(f"응답이 max_tokens({kw.get('max_tokens')})에서 잘렸습니다")
    if resp.stop_reason == "refusal":
        raise LLMError("모델이 응답을 거절했습니다(refusal)")
    return resp, time.perf_counter() - t


def call_json(model: str, system: str, user: str, schema: dict, max_tokens: int = 2048,
              effort: str | None = None) -> tuple[dict, Usage]:
    """JSON Schema로 고정한 답을 받는다(Structured Outputs). 같은 입력은 디스크 캐시에서 읽는다(비용 0)."""
    raw = json.dumps([model, system, user, schema, max_tokens, effort], ensure_ascii=False, sort_keys=True)
    path = CACHE_DIR / f"{hashlib.sha256(raw.encode('utf-8')).hexdigest()}.json"
    use_disk = os.environ.get("CHATBOT_NO_DISK_CACHE") != "1"  # Prefix cache 측정 때 끈다
    if use_disk and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["json"], Usage(cached=True)
    output_config: dict = {"format": {"type": "json_schema", "schema": schema}}
    if effort:
        output_config["effort"] = effort
    resp, dt = _create(model=model, max_tokens=max_tokens, system=_system(system),
                       messages=[{"role": "user", "content": user}], output_config=output_config)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON이 아닌 응답: {text[:80]!r}") from e
    usage = make_usage(model, resp.usage, dt)
    if not use_disk:
        return data, usage
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"json": data, "cost_usd": usage.cost_usd}, ensure_ascii=False), encoding="utf-8")
    return data, usage


def tool_loop(model: str, system: str, user: str, tools: list[dict], execute: Callable[[str, dict], str],
              max_calls: int = 3) -> tuple[list[dict], Usage]:
    """모델이 도구 호출을 고르면 앱이 execute로 실행해 돌려준다(Function calling).
    한 응답의 여러 tool_use는 모두 실행해 tool_result를 한 user 메시지로 돌려준다. 실행이 max_calls에 닿으면 끝낸다.
    반환: 실행한 호출 [{name, input, output, error}]과 합친 사용량. 모델의 마지막 글은 쓰지 않는다(답변은 따로 생성)."""
    messages: list[dict] = [{"role": "user", "content": user}]
    calls: list[dict] = []
    total = Usage(cached=False)
    for _ in range(MAX_ROUNDS):
        resp, dt = _create(model=model, max_tokens=TOOL_LOOP_MAX_TOKENS, system=_system(system), tools=tools,
                           tool_choice={"type": "auto"}, messages=messages)
        total = total + make_usage(model, resp.usage, dt)
        uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
        if resp.stop_reason != "tool_use" or not uses:
            break
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for b in uses:
            if len(calls) >= max_calls:
                break
            try:
                out, err = execute(b.name, b.input), None
            except Exception as e:  # 도구 실패는 모델에게 알리고 계속
                out, err = f"도구 실행 오류: {type(e).__name__}: {e}", str(e)
            calls.append({"name": b.name, "input": b.input, "output": out, "error": err})
            block = {"type": "tool_result", "tool_use_id": b.id, "content": out}
            if err:
                block["is_error"] = True
            results.append(block)
        if len(calls) >= max_calls:
            break
        messages.append({"role": "user", "content": results})
    return calls, total
