"""Claude API 백엔드 — 로컬 `LLM`(qa/llm.py)과 같은 `chat(messages, tools)` 인터페이스.

에이전트 루프·역할·도구는 그대로 두고 "두뇌"만 로컬 27B ↔ Claude로 바꿀 수 있게 한다.

- 내부 대화 형식(OpenAI식: system/user/assistant+tool_calls/tool)을 Messages API 형식으로 변환한다.
- Claude 응답의 content 블록(thinking 포함)은 `_claude` 키에 **원본 그대로** 보관했다가 다음 요청에 그대로 돌려준다
  (thinking 블록을 빼거나 바꾸면 안 됨 — 대화는 덧붙이기만 한다).
- 연속된 tool 결과는 user 메시지 하나의 tool_result 블록들로 묶는다.
- 비용: 응답 usage로 요청마다 계산해 `CostTracker`에 쌓고, 예산을 넘으면 `BudgetExceeded`로 멈춘다.

인증: ANTHROPIC_API_KEY 환경 변수, 없으면 ~/.config/anthropic/api_key 파일(권한 600). 키를 코드·로그에 남기지 않는다.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

KEY_FILE = Path.home() / ".config" / "anthropic" / "api_key"

# $ / 1M 토큰: (입력, 출력, 캐시 읽기, 캐시 쓰기) — 캐시 쓰기는 5분 TTL 기준 입력의 1.25배
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CostTracker:
    budget_usd: float | None = None
    usd: float = 0.0
    calls: int = 0
    tokens: dict = field(default_factory=lambda: {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0})

    def add(self, model: str, u) -> float:
        p_in, p_out, p_cr, p_cw = PRICES.get(model, PRICES["claude-opus-5-5"])
        inp, out = u.input_tokens or 0, u.output_tokens or 0
        cr, cw = getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0
        usd = (inp * p_in + out * p_out + cr * p_cr + cw * p_cw) / 1e6
        self.usd += usd
        self.calls += 1
        for k, v in (("input", inp), ("output", out), ("cache_read", cr), ("cache_write", cw)):
            self.tokens[k] += v
        return usd

    def check(self):
        if self.budget_usd is not None and self.usd >= self.budget_usd:
            raise BudgetExceeded(f"예산 ${self.budget_usd:.2f} 도달 (사용 ${self.usd:.2f}, 호출 {self.calls}회)")


def _api_key() -> str | None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return None                     # SDK가 환경 변수를 직접 읽는다
    if KEY_FILE.exists():
        return KEY_FILE.read_text().strip()
    raise RuntimeError(f"Claude API 키가 없다: ANTHROPIC_API_KEY 환경 변수나 {KEY_FILE} 파일을 만든다")


def _tools(tools: list[dict] | None) -> list[dict]:
    """OpenAI식 {"type":"function","function":{...}} → Messages API 도구 정의."""
    out = []
    for t in tools or []:
        f = t["function"]
        schema = f.get("parameters") or {"type": "object"}
        out.append({"name": f["name"], "description": f.get("description", ""), "input_schema": schema})
    return out


def _convert(messages: list[dict]) -> tuple[str, list[dict]]:
    system, out = [], []
    pending_results: list[dict] = []

    def flush():
        if pending_results:
            out.append({"role": "user", "content": list(pending_results)})
            pending_results.clear()

    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m["content"])
        elif role == "tool":
            pending_results.append({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]})
        elif role == "assistant":
            flush()
            if m.get("_claude") is not None:
                out.append({"role": "assistant", "content": m["_claude"]})   # 원본 블록 그대로
            else:                                                            # (다른 백엔드가 만든 메시지 — 섞어 쓰지 않는 것이 원칙)
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                for c in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                                   "input": json.loads(c["function"].get("arguments") or "{}")})
                out.append({"role": "assistant", "content": blocks})
        else:
            flush()
            out.append({"role": "user", "content": m["content"]})
    flush()
    return "\n\n".join(system), out


class ClaudeLLM:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 tracker: CostTracker | None = None):
        key = _api_key()
        self.client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.tracker = tracker or CostTracker()

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        self.tracker.check()
        system, msgs = _convert(messages)
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, messages=msgs,
                      output_config={"effort": self.effort},
                      cache_control={"type": "ephemeral"})            # 대화가 길어지는 에이전트 루프 → 앞부분 캐시
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = _tools(tools)
        if self.model in ("claude-opus-5-5", "claude-sonnet-5-5"):
            # 안전 분류기가 거절하면 서버가 다른 모델로 이어서 처리 (기본 켬)
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        t0 = time.perf_counter()
        try:
            r = self.client.beta.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            raise RuntimeError(f"Claude 요청 오류(400): {e.message}") from e
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Claude API 키가 잘못됐다") from e
        except anthropic.RateLimitError as e:
            raise RuntimeError("Claude 요청 한도 초과(429) — 잠시 뒤 다시") from e
        sec = time.perf_counter() - t0
        usd = self.tracker.add(self.model, r.usage)
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [{"id": b.id, "type": "function",
                  "function": {"name": b.name, "arguments": json.dumps(b.input, ensure_ascii=False)}}
                 for b in r.content if b.type == "tool_use"]
        if r.stop_reason == "refusal":
            text = (text + "\n[refusal]").strip()
        msg = {"role": "assistant", "content": text or None, "tool_calls": calls,
               "_claude": [b.to_dict() for b in r.content]}
        u = r.usage
        usage = {"tokens_in": (u.input_tokens or 0) + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0),
                 "tokens_out": u.output_tokens or 0, "sec": sec, "usd": round(usd, 5),
                 "cache_read": u.cache_read_input_tokens or 0, "stop": r.stop_reason}
        return msg, usage
