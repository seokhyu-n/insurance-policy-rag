"""chatbot.eval.cache_measure: Prefix cache 측정 표 계산 (API 없이)."""

from chatbot.eval import cache_measure as cm

MODELS = {"rewrite": "claude-haiku-5-5", "classify": "claude-haiku-5-5", "judge": "claude-haiku-5-5",
          "summary": "claude-haiku-5-5", "tool_loop": "claude-sonnet-5-5", "answer": "claude-sonnet-5-5"}


def _s(inp, read, write, out=10, cost=0.0):
    return {"input_tokens": inp, "output_tokens": out, "cache_read_tokens": read, "cache_write_tokens": write,
            "cost_usd": cost, "latency_s": 1.0, "disk_cached": False}


def test_hit_rate_uses_total_input():
    assert cm.total_input(_s(100, 900, 0)) == 1000
    assert cm.hit_rate(_s(100, 900, 0)) == 0.9
    assert cm.hit_rate(_s(0, 0, 0)) == 0.0


def test_no_cache_cost_is_all_input_at_base_price():
    # sonnet 입력 $2/1M, 출력 $10/1M
    assert abs(cm.no_cache_cost(_s(100, 900, 0, out=100), "claude-sonnet-5-5") - (1000 * 2 + 100 * 10) / 1e6) < 1e-12


def test_tables_render():
    turns = [{"latency_s": 20.0, "steps": {"rewrite": _s(50, 0, 1000, cost=0.0002),
                                           "answer": _s(800, 1800, 0, cost=0.002)}},
             {"latency_s": 1.5, "steps": {"summary": _s(600, 0, 0, cost=0.0001)}}]
    st = cm.step_table(turns, MODELS)
    assert "② 재작성" in st and "1,000" in st and "⑥ 답변" in st and "69%" in st  # 1800/2600
    tt = cm.turn_table(turns, MODELS)
    assert "| 1 |" in tt and "| 요약 |" in tt
