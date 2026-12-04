"""chatbot.llm: 구조화 출력·도구 루프·비용·캐시. 가짜 클라이언트로만 시험한다(API 안 부름)."""

from types import SimpleNamespace as NS

import pytest

from chatbot import llm


def _usage(i=100, o=20, cr=0, cw=0):
    return NS(input_tokens=i, output_tokens=o, cache_read_input_tokens=cr, cache_creation_input_tokens=cw)


def _text(t):
    return NS(type="text", text=t)


def _tool(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def _resp(content, stop="end_turn", usage=None):
    return NS(content=content, stop_reason=stop, usage=usage or _usage())


class Fake:
    """messages.create(**kw)를 기록하고 준비한 응답을 차례로 돌려준다(마지막 것은 계속 반복)."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.sent = []
        self.messages = self

    def create(self, **kw):
        self.sent.append(kw)
        return self.responses[min(len(self.sent), len(self.responses)) - 1]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)

    def install(*responses):
        f = Fake(*responses)
        llm.set_client(f)
        return f

    yield install
    llm.set_client(None)


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def test_call_json_parses_and_caches(fake):
    f = fake(_resp([_text('{"a": 1}')]))
    out, u = llm.call_json("claude-haiku-5-5", "sys", "user", SCHEMA)
    assert out == {"a": 1} and u.cached is False
    out2, u2 = llm.call_json("claude-haiku-5-5", "sys", "user", SCHEMA)
    assert out2 == {"a": 1} and u2.cached is True and u2.cost_usd == 0.0
    assert len(f.sent) == 1


def test_call_json_skips_thinking_blocks(fake):
    fake(_resp([NS(type="thinking", thinking=""), _text('{"a": 2}')]))
    out, _ = llm.call_json("claude-sonnet-5-5", "sys", "u", SCHEMA)
    assert out == {"a": 2}


def test_call_json_sends_output_config_and_cache_control(fake):
    f = fake(_resp([_text('{"a": 1}')]))
    llm.call_json("claude-sonnet-5-5", "sys", "user", SCHEMA, effort="low")
    kw = f.sent[0]
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert kw["output_config"]["effort"] == "low"
    assert kw["system"][0]["text"] == "sys" and kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in kw and kw.get("thinking", {}).get("type") != "disabled"


def test_call_json_raises_on_max_tokens(fake):
    fake(_resp([_text('{"a"')], stop="max_tokens"))
    with pytest.raises(llm.LLMError, match="max_tokens"):
        llm.call_json("claude-haiku-5-5", "s", "u", SCHEMA)


def test_call_json_raises_on_refusal(fake):
    fake(_resp([], stop="refusal"))
    with pytest.raises(llm.LLMError, match="refusal"):
        llm.call_json("claude-haiku-5-5", "s", "u", SCHEMA)


def test_call_json_wraps_api_error(fake):
    f = fake()

    def boom(**kw):
        raise ConnectionError("네트워크")

    f.create = boom
    with pytest.raises(llm.LLMError):
        llm.call_json("claude-haiku-5-5", "s", "u", SCHEMA)


def test_failed_call_is_not_cached(fake, tmp_path):
    fake(_resp([], stop="refusal"))
    with pytest.raises(llm.LLMError):
        llm.call_json("claude-haiku-5-5", "s", "u", SCHEMA)
    assert list(tmp_path.glob("*.json")) == []


def test_usage_cost():
    u = llm.make_usage("claude-sonnet-5-5", _usage(i=1_000_000, o=0), 0.0)
    assert abs(u.cost_usd - 2.0) < 1e-9
    u = llm.make_usage("claude-haiku-5-5", _usage(i=0, o=1_000_000, cr=1_000_000, cw=1_000_000), 0.0)
    assert abs(u.cost_usd - (0.50 + 0.10 * 0.1 + 0.10 * 1.25)) < 1e-9
    assert u.cache_read_tokens == 1_000_000 and u.cache_write_tokens == 1_000_000


def test_tool_loop_executes_and_returns_results_in_one_message(fake):
    f = fake(_resp([_tool("t1", "search_policy", {"query": "a"}), _tool("t2", "search_policy", {"query": "b"})],
                   stop="tool_use"),
             _resp([_text("끝")]))
    seen = []
    calls, usage = llm.tool_loop("claude-sonnet-5-5", "sys", "q", [{"name": "search_policy"}],
                                 lambda n, i: seen.append(i) or f"결과 {i['query']}")
    assert [c["input"]["query"] for c in calls] == ["a", "b"] and calls[0]["output"] == "결과 a"
    last_user = f.sent[1]["messages"][-1]
    assert last_user["role"] == "user"
    assert [b["tool_use_id"] for b in last_user["content"]] == ["t1", "t2"]
    assert all(b["type"] == "tool_result" for b in last_user["content"])
    assert usage.input_tokens == 200  # 두 번 호출한 합


def test_tool_loop_stops_at_cap(fake):
    f = fake(_resp([_tool("t", "search_policy", {"query": "x"})], stop="tool_use"))
    calls, _ = llm.tool_loop("claude-sonnet-5-5", "s", "q", [], lambda n, i: "r", max_calls=3)
    assert len(calls) == 3
    assert len(f.sent) == 3


def test_tool_loop_cap_inside_one_response(fake):
    fake(_resp([_tool(f"t{i}", "search_policy", {"query": str(i)}) for i in range(5)], stop="tool_use"))
    calls, _ = llm.tool_loop("claude-sonnet-5-5", "s", "q", [], lambda n, i: "r", max_calls=3)
    assert [c["input"]["query"] for c in calls] == ["0", "1", "2"]


def test_tool_loop_tool_error_becomes_error_result(fake):
    f = fake(_resp([_tool("t1", "get_clause", {"chunk_id": "x"})], stop="tool_use"), _resp([_text("끝")]))

    def bad(n, i):
        raise KeyError("x")

    calls, _ = llm.tool_loop("claude-sonnet-5-5", "s", "q", [], bad)
    block = f.sent[1]["messages"][-1]["content"][0]
    assert block["is_error"] is True and calls[0]["error"]


def test_tool_loop_tool_choice_auto(fake):
    f = fake(_resp([_text("검색 안 함")]))
    calls, _ = llm.tool_loop("claude-sonnet-5-5", "s", "q", [{"name": "x"}], lambda n, i: "r")
    assert calls == []
    assert f.sent[0].get("tool_choice", {"type": "auto"}) == {"type": "auto"}
    assert f.sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_disk_cache_can_be_turned_off(monkeypatch, tmp_path):
    """Prefix cache 측정 때는 디스크 캐시를 끄고 실제로 API를 부른다(CHATBOT_NO_DISK_CACHE=1)."""
    from chatbot import llm

    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    calls = []

    class Resp:
        stop_reason = "end_turn"
        content = [type("B", (), {"type": "text", "text": '{"a": 1}'})()]
        usage = type("U", (), {"input_tokens": 5, "output_tokens": 2, "cache_read_input_tokens": 700,
                               "cache_creation_input_tokens": 0})()

    class Client:
        class messages:
            @staticmethod
            def create(**kw):
                calls.append(kw)
                return Resp()

    llm.set_client(Client())
    try:
        llm.call_json("claude-haiku-5-5", "sys", "u", {"type": "object"})
        _, u = llm.call_json("claude-haiku-5-5", "sys", "u", {"type": "object"})
        assert len(calls) == 1 and u.cached  # 기본: 두 번째는 디스크 캐시
        monkeypatch.setenv("CHATBOT_NO_DISK_CACHE", "1")
        _, u = llm.call_json("claude-haiku-5-5", "sys", "u", {"type": "object"})
        assert len(calls) == 2 and not u.cached and u.cache_read_tokens == 700
    finally:
        llm.set_client(None)
