import json

import pytest

from rag import llm


class _FakeUsage:
    input_tokens = 1000
    output_tokens = 200


class _FakeBlock:
    type = "text"
    text = '{"a": 1}'


class _FakeResp:
    stop_reason = "end_turn"
    content = [_FakeBlock()]
    usage = _FakeUsage()


class _FakeClient:
    def __init__(self):
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        return _FakeResp()


def test_llm_cache_hit_skips_network(tmp_path, monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(llm, "_client", lambda: fake)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    r1 = llm.call("claude-sonnet-5-5", "sys", "user", schema=schema)
    assert fake.calls == 1 and r1["cached"] is False and r1["json"] == {"a": 1}
    assert abs(r1["cost_usd"] - (1000 * 2 + 200 * 10) / 1e6) < 1e-12
    r2 = llm.call("claude-sonnet-5-5", "sys", "user", schema=schema)
    assert fake.calls == 1 and r2["cached"] is True and r2["json"] == {"a": 1}
    assert r2["cost_usd"] == 0.0
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_truncated_response_raises_and_is_not_cached(tmp_path, monkeypatch):
    class Trunc(_FakeResp):
        stop_reason = "max_tokens"

    fake = _FakeClient()
    fake.create = lambda **kw: Trunc()
    monkeypatch.setattr(llm, "_client", lambda: fake)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="max_tokens"):
        llm.call("claude-sonnet-5-5", "s", "u", schema={"type": "object"})
    assert list(tmp_path.glob("*.json")) == []


def test_transient_error_retried_once_then_cached(tmp_path, monkeypatch):
    fake = _FakeClient()
    state = {"n": 0}

    def create(**kw):
        state["n"] += 1
        if state["n"] == 1:
            raise ConnectionError("일시 오류")
        return _FakeResp()

    fake.create = create
    monkeypatch.setattr(llm, "_client", lambda: fake)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    r = llm.call("claude-sonnet-5-5", "s", "u", schema={"type": "object"})
    assert state["n"] == 2 and r["json"] == {"a": 1}
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_persistent_error_raises_clear_error(tmp_path, monkeypatch):
    fake = _FakeClient()

    def create(**kw):
        raise ConnectionError("x")

    fake.create = create
    monkeypatch.setattr(llm, "_client", lambda: fake)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="API 호출 실패"):
        llm.call("m", "s", "u")
    assert list(tmp_path.glob("*.json")) == []


def test_max_tokens_in_cache_key():
    assert llm._key("m", "s", "u", None, 100) != llm._key("m", "s", "u", None, 200)


def test_effort_goes_to_output_config_and_is_cached_separately(tmp_path, monkeypatch):
    sent = []
    fake = _FakeClient()
    fake.create = lambda **kw: sent.append(kw) or _FakeResp()
    monkeypatch.setattr(llm, "_client", lambda: fake)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    schema = {"type": "object"}
    llm.call("claude-opus-5-5", "s", "u", schema=schema)
    llm.call("claude-opus-5-5", "s", "u", schema=schema, effort="high")
    assert "effort" not in sent[0]["output_config"]
    assert sent[1]["output_config"]["effort"] == "high" and "format" in sent[1]["output_config"]
    assert len(list(tmp_path.glob("*.json"))) == 2  # effort가 다르면 다른 캐시


def test_cache_key_without_effort_is_unchanged():
    # effort를 안 쓰면 예전 캐시 키 그대로 (기존 저장 결과·캐시를 다시 부르지 않게)
    assert llm._key("m", "s", "u", None, 10) == llm._key("m", "s", "u", None, 10, None)
