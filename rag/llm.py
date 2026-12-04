"""Anthropic 호출 래퍼: 디스크 캐시 + 비용 계산. 키는 환경변수 또는 .env에서만 읽고 출력하지 않는다."""
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "llm"

# 100만 토큰당 달러 (입력, 출력)
PRICE_SONNET = (2.0, 10.0)
PRICE_HAIKU = (0.10, 0.50)
PRICE_OPUS = (4.0, 20.0)
RETRY_WAIT_S = 2.0


def _api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY="):
                _, _, v = line.partition("=")
                return v.strip().strip('"').strip("'")
    raise RuntimeError("ANTHROPIC_API_KEY가 환경변수나 .env에 없습니다")


def _client():
    import anthropic
    return anthropic.Anthropic(api_key=_api_key())


def _cost(model: str, usage) -> float:
    pin, pout = PRICE_HAIKU if "haiku" in model else PRICE_OPUS if "opus" in model else PRICE_SONNET
    return (usage.input_tokens * pin + usage.output_tokens * pout) / 1e6


def _key(model, system, user, schema, max_tokens, effort=None) -> str:
    parts = [model, system, user, schema, max_tokens]
    if effort is not None:  # effort를 안 쓰면 예전 키 그대로 (기존 캐시 유지)
        parts.append({"effort": effort})
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def call(model: str, system: str, user: str, schema: dict | None = None,
         max_tokens: int = 1024, effort: str | None = None) -> dict:
    """반환: {"text", "json", "cached", "cost_usd"}. 캐시 적중이면 네트워크 호출 없음(cost 0).
    effort: "low"~"max" (output_config.effort, 생각 깊이). None이면 모델 기본값."""
    path = CACHE_DIR / f"{_key(model, system, user, schema, max_tokens, effort)}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return {"text": d["text"], "json": d["json"], "cached": True, "cost_usd": 0.0}

    kwargs = dict(model=model, max_tokens=max_tokens, system=system,
                  messages=[{"role": "user", "content": user}])
    if schema is not None:
        kwargs["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    if effort is not None:
        kwargs.setdefault("output_config", {})["effort"] = effort
    client = _client()
    try:
        resp = client.messages.create(**kwargs)
    except Exception:  # 일시 오류 가능성: 짧게 기다렸다 한 번만 다시 시도
        time.sleep(RETRY_WAIT_S)
        try:
            resp = client.messages.create(**kwargs)
        except Exception as e:
            raise RuntimeError(f"Anthropic API 호출 실패(재시도 1회 후): {type(e).__name__}") from e
    if getattr(resp, "stop_reason", None) == "max_tokens":
        raise RuntimeError(f"응답이 max_tokens({max_tokens})에서 잘렸습니다. 캐시하지 않음")
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    data = json.loads(text) if schema is not None else None
    cost = _cost(model, resp.usage)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "json": data, "cost_usd": cost,
                                "input_tokens": resp.usage.input_tokens,
                                "output_tokens": resp.usage.output_tokens},
                               ensure_ascii=False), encoding="utf-8")
    return {"text": text, "json": data, "cached": False, "cost_usd": cost}
