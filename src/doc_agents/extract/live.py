"""실행 모드: 실제 서버(2B·27B·decider)를 정책이 정한 순서대로 부른다.

    uv run python -m doc_agents.extract.live --set real3 --policy S5_decider

정책 코드는 재생 모드와 같다(policies.py). 결과: runs/live/<세트>__<정책>.jsonl (표마다 최종 모델, 단계별 초).
"""
from __future__ import annotations

import argparse
import json
import time

from ko_table_vlm.data import load_manifest
from ko_table_vlm.predict import ApiBackend

from .decider import Decider
from .policies import POLICIES, Params
from .replay import PARAMS_PATH
from .rules import RuleResult, check, table_html
from .sets import MODELS, ROOT, SETS


class LiveCalls:
    def __init__(self, sid: str, image: str, pdf_dir, backends: dict, decider: Decider):
        self.sid, self.image, self.pdf_dir = sid, image, pdf_dir
        self.backends, self.decider = backends, decider
        self.steps: list[tuple[str, float]] = []
        self._out: dict = {}
        self._rule: dict = {}
        self._p: dict = {}
        self._route = None

    def output(self, m):
        if m not in self._out:
            t0 = time.perf_counter()
            res = self.backends[m](self.image)
            self.steps.append((f"model:{m}", time.perf_counter() - t0))
            self._out[m] = res
        return table_html(self._out[m]["output"])

    def rule(self, m) -> RuleResult:
        if m not in self._rule:
            t0 = time.perf_counter()
            o = self._out[m]
            self._rule[m] = check(o["output"], o.get("finish_reason"), self.pdf_dir, self.sid)
            self.steps.append((f"rule:{m}", time.perf_counter() - t0))
        return self._rule[m]

    def p_match(self, m):
        h = self.output(m)
        if h is None:
            return None
        if m not in self._p:
            p, dt = self.decider.verify(self.image, h)
            self.steps.append((f"verify:{m}", dt))
            self._p[m] = p
        return self._p[m]

    def route(self):
        if self._route is None:
            self._route, dt = self.decider.route(self.image)
            self.steps.append(("route", dt))
        return self._route


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--policy", required=True, choices=list(POLICIES))
    a = ap.parse_args()
    params = json.loads(PARAMS_PATH.read_text()).get(a.policy, {}) if PARAMS_PATH.exists() else {}
    p = Params(**params)
    backends = {m: ApiBackend(c["base_url"], c["model"], "html", 4096, 900) for m, c in MODELS.items()}
    dec = Decider()
    out = ROOT / "runs/live" / f"{a.set}__{a.policy}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in load_manifest(SETS[a.set]["manifest"]):
            c = LiveCalls(r["id"], r["image_path"], SETS[a.set]["pdfs"], backends, dec)
            t0 = time.perf_counter()
            d = POLICIES[a.policy](c, p)
            wall = time.perf_counter() - t0
            f.write(json.dumps({"id": r["id"], "model": d.model, "reason": d.reason, "html": d.html,
                                "wall_s": wall, "steps": c.steps}, ensure_ascii=False) + "\n")
            print(r["id"], d.model, d.reason, f"{wall:.1f}s", flush=True)


if __name__ == "__main__":
    main()
