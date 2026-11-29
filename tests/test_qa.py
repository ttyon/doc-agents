"""질의응답 에이전트: 계산기 안전성, 에이전트 루프 종료·반복 방지 (서버 없이 가짜 LLM으로)."""
import json

import pytest

from doc_agents.qa.agent import Agent, Tool, Trace
from doc_agents.qa.tools import calc


def test_calc_arithmetic_and_rounding():
    assert calc("(8785-7084)/7084*100")["value"] == pytest.approx(24.0119, abs=1e-3)
    assert calc("round(2562.2/3351.4*100, 1)")["value"] == 76.5
    assert calc("1,234 - 34")["value"] == 1200          # 천 단위 쉼표 허용
    assert calc("max(1, 2) + min(3, 4)")["value"] == 5


@pytest.mark.parametrize("bad", ["__import__('os').system('ls')", "open('x')", "(1).__class__", "a + 1", "[1,2]"])
def test_calc_rejects_code(bad):
    with pytest.raises(Exception):
        calc(bad)


class FakeLLM:
    """정해진 순서로 assistant 메시지를 돌려주는 가짜 LLM."""

    def __init__(self, script):
        self.script = list(script)

    def chat(self, messages, tools=None):
        msg = self.script.pop(0)
        return msg, {"tokens_in": 10, "tokens_out": 5, "sec": 0.01}


def call(name, **args):
    return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def msg(*calls, content=None):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def test_agent_runs_tool_then_reports():
    add = Tool("add", "더하기", {"type": "object"}, lambda a, b: {"sum": a + b})
    llm = FakeLLM([msg(call("add", a=1, b=2)), msg(call("report", result={"answer": 3}))])
    tr = Trace()
    out = Agent("t", "sys", [add], llm).run("1+2?", tr)
    assert out == {"answer": 3}
    assert [e["kind"] for e in tr.events] == ["start", "llm", "tool", "llm", "tool", "report"]


def test_agent_blocks_repeated_calls_and_stops_at_max_steps():
    n = {"calls": 0}

    def f():
        n["calls"] += 1
        return {"ok": True}
    t = Tool("same", "같은 호출", {"type": "object"}, f)
    llm = FakeLLM([msg(call("same"))] * 4)
    out = Agent("t", "sys", [t], llm, max_steps=4).run("loop", Trace())
    assert n["calls"] == 2            # 세 번째부터는 실행하지 않고 오류를 돌려줌
    assert "error" in out


def test_tool_errors_are_returned_not_raised():
    boom = Tool("boom", "오류", {"type": "object"}, lambda: 1 / 0)
    llm = FakeLLM([msg(call("boom")), msg(call("report", result={"answer": None}))])
    tr = Trace()
    out = Agent("t", "sys", [boom], llm).run("x", tr)
    assert out == {"answer": None}
    assert "ZeroDivisionError" in next(e for e in tr.events if e["kind"] == "tool")["result"]


def test_reviewer_normalizes_descriptive_expressions():
    from doc_agents.qa.agents import normalize_expr
    assert calc(normalize_expr("21500 - 20320 = 1180"))["value"] == 1180
    assert calc(normalize_expr("21,500 - 20,320 = 1,180"))["value"] == 1180
    assert calc(normalize_expr("6,049 (표 원문 그대로)"))["value"] == 6049
    assert calc(normalize_expr("△11,455"))["value"] == -11455
    assert normalize_expr("표 원값 그대로 (50~59세 행, 전혀 열)") is None      # 못 읽으면 판단 안 함
    assert normalize_expr("표에 적힌 값 그대로: △11,455 (△=음수)") is None


def test_report_accepts_json_string():
    llm = FakeLLM([msg(call("report", result=json.dumps({"answer": 3})))])
    assert Agent("t", "sys", [], llm).run("x", Trace()) == {"answer": 3}
