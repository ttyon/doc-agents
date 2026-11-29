"""에이전트 실행 루프 하나 — 모든 에이전트(지휘·탐색·계산·단일)가 이 클래스를 쓴다.

루프: 모델 호출 → 도구 호출이 있으면 실행하고 결과를 대화에 붙임 → 다시 모델 호출 …
끝나는 조건: `report` 도구 호출(결과 제출) / 도구 호출 없이 답함 / 최대 단계 / 같은 호출 3번 반복.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

from .llm import LLM


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                      # JSON schema
    fn: Callable[..., object]

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


class Trace:
    """모든 사건을 한 줄 JSON으로 (006 실행 기록)."""

    def __init__(self):
        self.events: list[dict] = []
        self.t0 = time.perf_counter()

    def add(self, agent: str, kind: str, **kw):
        self.events.append({"t": round(time.perf_counter() - self.t0, 3), "agent": agent, "kind": kind, **kw})


def _short(x, n=300) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + "…"


@dataclass
class Agent:
    name: str
    system: str
    tools: list[Tool]
    llm: LLM
    max_steps: int = 6
    report_schema: dict = field(default_factory=lambda: {"type": "object"})

    def run(self, task: str, trace: Trace) -> dict:
        """task를 받아 report(JSON)를 돌려준다. 실패하면 {"error": ...}."""
        report_tool = Tool("report", "작업 결과를 JSON으로 제출하고 끝낸다. 반드시 마지막에 한 번 호출한다.",
                           {"type": "object", "properties": {"result": self.report_schema}, "required": ["result"]},
                           lambda result: result)
        tools = {t.name: t for t in self.tools + [report_tool]}
        specs = [t.spec() for t in tools.values()]
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        seen: dict[str, int] = {}
        trace.add(self.name, "start", task=_short(task))
        for step in range(self.max_steps):
            msg, usage = self.llm.chat(msgs, specs)
            trace.add(self.name, "llm", step=step, **usage, content=_short(msg["content"] or ""))
            msgs.append({k: v for k, v in msg.items() if v or k == "content"})
            if not msg["tool_calls"]:
                # 도구 없이 답하면 그 텍스트를 결과로 (형식 어김 — 기록해 둔다)
                trace.add(self.name, "report", result=_short(msg["content"] or ""), note="no_report_tool")
                return {"text": msg["content"] or "", "_no_report": True}
            for call in msg["tool_calls"]:
                name = call["function"]["name"]
                raw = call["function"].get("arguments") or "{}"
                key = name + raw
                seen[key] = seen.get(key, 0) + 1
                try:
                    args = json.loads(raw)
                except json.JSONDecodeError:
                    args, out = {}, {"error": f"인자 JSON 파싱 실패: {raw[:200]}"}
                else:
                    if name not in tools:
                        out = {"error": f"없는 도구: {name}"}
                    elif seen[key] >= 3:
                        out = {"error": "같은 호출을 3번 반복함 — 다른 방법을 쓰거나 report로 끝내라"}
                    else:
                        t0 = time.perf_counter()
                        try:
                            out = tools[name].fn(**args)
                        except Exception as e:  # noqa: BLE001  도구 오류는 모델에게 돌려준다
                            out = {"error": f"{type(e).__name__}: {e}"}
                        trace.add(self.name, "tool", name=name, args=_short(args), result=_short(out),
                                  sec=round(time.perf_counter() - t0, 3))
                if name == "report" and isinstance(out, str):
                    # 모델이 결과를 JSON 객체 대신 JSON 문자열로 넘기는 경우 (Claude에서 관찰, 009)
                    try:
                        parsed = json.loads(out)
                        out = parsed if isinstance(parsed, dict) else out
                    except json.JSONDecodeError:
                        pass
                if name == "report" and isinstance(out, dict) and "error" not in out:
                    trace.add(self.name, "report", result=_short(out))
                    return out
                msgs.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name,
                             "content": json.dumps(out, ensure_ascii=False)})
        trace.add(self.name, "report", result="max_steps", note="max_steps")
        return {"error": f"{self.max_steps}단계 안에 끝내지 못함"}
