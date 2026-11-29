"""OpenAI 호환 chat + tools 클라이언트 (llm-serving 27B, 127.0.0.1:8080)."""
from __future__ import annotations

import time

import httpx

from ko_table_vlm.predict import api_key

BASE_URL = "http://127.0.0.1:8080/v1"
MODEL = "models/Qwen3.8-27B-4bit"


class LLM:
    def __init__(self, base_url: str = BASE_URL, model: str = MODEL, max_tokens: int = 1024, timeout: float = 600):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key()}"})

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict, dict]:
        """(assistant 메시지, {"tokens_in", "tokens_out", "sec"})"""
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens, "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        t0 = time.perf_counter()
        for attempt in range(6):
            r = self.client.post(self.url, json=body)
            if r.status_code != 503:
                break
            time.sleep(10 * (attempt + 1))
        r.raise_for_status()
        j = r.json()
        msg = j["choices"][0]["message"]
        u = j.get("usage") or {}
        return ({"role": "assistant", "content": msg.get("content"), "tool_calls": msg.get("tool_calls") or []},
                {"tokens_in": u.get("prompt_tokens", 0), "tokens_out": u.get("completion_tokens", 0),
                 "sec": time.perf_counter() - t0})
