"""pplx-decider 서비스 클라이언트 (services/decider/serve.sh, 127.0.0.1:8092)."""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import httpx

from ko_table_vlm.predict import api_key

from .sets import DECIDER_URL, QUESTIONS


def _data_url(path: str) -> str:
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(Path(path).read_bytes()).decode()}"


class Decider:
    def __init__(self, url: str = DECIDER_URL, timeout: float = 120):
        self.url = url
        self.q = json.loads(QUESTIONS.read_text())
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key()}"})

    def ask(self, state, questions: dict, image: str | None = None) -> tuple[dict, float]:
        """(answers, 걸린 초). 입력이 너무 길면 answers = {"error": ...}."""
        body = {"state": state, "questions": questions, "images": [_data_url(image)] if image else []}
        t0 = time.perf_counter()
        r = self.client.post(self.url, json=body)
        dt = time.perf_counter() - t0
        if r.status_code == 400:
            return {"error": r.json().get("error", {}).get("message", "bad request")}, dt
        r.raise_for_status()
        return r.json()["answers"], dt

    def verify(self, image: str, html: str) -> tuple[float | None, float]:
        """P(추출 HTML이 이미지의 표와 일치). 입력 초과면 None."""
        ans, dt = self.ask(html, {"v": self.q["verify"]}, image)
        return (None if "error" in ans else ans["v"]["noul"]), dt

    def route(self, image: str) -> tuple[dict, float]:
        """표 유형(choice)과 복잡도(score 0~4)."""
        ans, dt = self.ask("A table image from a Korean public-sector document.",
                           {"route": self.q["route"], "complexity": self.q["complexity"]}, image)
        if "error" in ans:
            return {"type": None, "type_conf": 0.0, "complexity": None}, dt
        return {"type": ans["route"]["choice"], "type_conf": ans["route"]["confidence"],
                "complexity": ans["complexity"]["score"]}, dt
