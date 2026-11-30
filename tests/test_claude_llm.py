"""Claude 백엔드: 네트워크 없이 형식 변환·비용·예산을 확인 (가짜 클라이언트)."""
import json
from types import SimpleNamespace as NS

import pytest

from doc_agents.qa import claude_llm
from doc_agents.qa.agent import Agent, Tool, Trace
from doc_agents.qa.claude_llm import BudgetExceeded, ClaudeLLM, CostTracker, _convert, _tools


def block(**kw):
    return NS(**kw, to_dict=lambda kw=kw: dict(kw))


def resp(blocks, stop="tool_use", inp=100, out=20, cr=0, cw=0):
    return NS(content=blocks, stop_reason=stop,
              usage=NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=cr, cache_creation_input_tokens=cw))


class FakeClient:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        return self.responses.pop(0)


@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-real")
    return ClaudeLLM(tracker=CostTracker(budget_usd=1.0))


def test_tools_and_convert():
    spec = [{"type": "function", "function": {"name": "calc", "description": "계산", "parameters": {"type": "object"}}}]
    assert _tools(spec) == [{"name": "calc", "description": "계산", "input_schema": {"type": "object"}}]
    raw = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "tool_use", "id": "t1", "name": "calc", "input": {}}]
    system, msgs = _convert([
        {"role": "system", "content": "규칙"},
        {"role": "user", "content": "질문"},
        {"role": "assistant", "content": None, "tool_calls": [], "_claude": raw},
        {"role": "tool", "tool_call_id": "t1", "name": "calc", "content": "{\"value\": 1}"},
        {"role": "tool", "tool_call_id": "t2", "name": "calc", "content": "{\"value\": 2}"},
    ])
    assert system == "규칙"
    assert msgs[1] == {"role": "assistant", "content": raw}            # thinking 포함 원본 그대로
    assert msgs[2]["role"] == "user" and [b["tool_use_id"] for b in msgs[2]["content"]] == ["t1", "t2"]  # 한 메시지로 묶음


def test_agent_loop_with_claude_backend(llm):
    llm.client = FakeClient([
        resp([block(type="thinking", thinking="", signature="s"),
              block(type="tool_use", id="u1", name="add", input={"a": 1, "b": 2})]),
        resp([block(type="tool_use", id="u2", name="report", input={"result": {"answer": 3}})]),
    ])
    add = Tool("add", "더하기", {"type": "object"}, lambda a, b: {"sum": a + b})
    out = Agent("t", "sys", [add], llm).run("1+2?", Trace())
    assert out == {"answer": 3}
    second = llm.client.requests[1]
    assert second["messages"][1]["content"][0]["type"] == "thinking"     # 이전 응답이 그대로 되돌아감
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert second["model"] == "claude-opus-5-5" and second["output_config"] == {"effort": "medium"}
    assert second["fallbacks"] == "default" and second["cache_control"] == {"type": "ephemeral"}


def test_cost_and_budget(llm):
    # 입력 1M·출력 0.1M 토큰 = $4 + $2 = $6 → 예산 $1 초과 → 다음 호출 전에 멈춤
    llm.client = FakeClient([resp([block(type="text", text="끝")], stop="end_turn", inp=1_000_000, out=100_000)])
    msg, u = llm.chat([{"role": "user", "content": "hi"}])
    assert u["usd"] == pytest.approx(6.0) and msg["content"] == "끝"
    with pytest.raises(BudgetExceeded):
        llm.chat([{"role": "user", "content": "again"}])


def test_missing_key_is_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(claude_llm, "KEY_FILE", tmp_path / "none")
    with pytest.raises(RuntimeError, match="API 키가 없다"):
        ClaudeLLM()
