"""구성 S1~S7 (003 사전 등록).

정책은 `Calls`만 보고 결정한다. Calls는 두 가지 구현이 있다:
- ReplayCalls: 미리 기록한 모델 출력·판단을 꺼내 쓴다 (기준값 탐색, 구성 비교)
- LiveCalls (live.py): 실제 서버를 부른다
어느 쪽이든 정책이 실제로 부른 단계만 `steps`에 (이름, 초)로 쌓인다 → 지연 = 합계.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .rules import RuleResult


class Calls(Protocol):
    steps: list[tuple[str, float]]

    def output(self, m: str) -> str | None: ...       # 모델 m의 정규화된 표 HTML (부르면 비용 발생)
    def rule(self, m: str) -> RuleResult: ...          # 규칙 검사 (output 이후)
    def p_match(self, m: str) -> float | None: ...     # decider 검증 P(일치)
    def route(self) -> dict: ...                       # decider 유형·복잡도


@dataclass
class Params:
    tau: float = 0.5                  # P(일치) < tau 면 재처리
    rho: float = 0.9                  # PDF 텍스트 대조 기준
    kappa: float | None = None        # S7: 복잡도 ≥ kappa 면 바로 27B (None = 사용 안 함)
    type_map: dict = field(default_factory=dict)  # S7: 표 유형 → "C" | "zs"

    def to_dict(self) -> dict:
        return {"tau": self.tau, "rho": self.rho, "kappa": self.kappa, "type_map": self.type_map}


@dataclass
class Decision:
    model: str            # 최종 출력을 낸 모델
    html: str | None
    reason: str           # 사람이 읽는 판단 경로


def _final_27b(c: Calls, tried: list[str]) -> Decision:
    """마지막 단계: 27B 결과를 그대로. 파싱 불가면 앞 단계 결과 중 P(일치)가 가장 높은 것."""
    h = c.output("27b")
    if h is not None:
        return Decision("27b", h, "27B 사용")
    cands = [(c.p_match(m) or 0.0, m) for m in tried if c.output(m) is not None]
    if cands:
        _, m = max(cands)
        return Decision(m, c.output(m), "27B 파싱 불가 → 앞 단계 중 P 최고")
    return Decision("27b", None, "모두 파싱 불가")


def single(m: str):
    def f(c: Calls, p: Params) -> Decision:
        return Decision(m, c.output(m), f"{m} 단독")
    return f


def s4_rule_cascade(c: Calls, p: Params) -> Decision:
    c.output("C")
    if c.rule("C").passes(p.rho):
        return Decision("C", c.output("C"), "C 규칙 통과")
    return _final_27b(c, ["C"])


def _verified(c: Calls, m: str, p: Params) -> bool:
    if c.output(m) is None or not c.rule(m).passes(p.rho):
        return False
    pm = c.p_match(m)
    return pm is not None and pm >= p.tau


def s5_decider_cascade(c: Calls, p: Params) -> Decision:
    if _verified(c, "C", p):
        return Decision("C", c.output("C"), "C 규칙·decider 통과")
    return _final_27b(c, ["C"])


def s6_selector(c: Calls, p: Params) -> Decision:
    ok = []
    for m in ("C", "zs"):
        if c.output(m) is not None and c.rule(m).passes(p.rho):
            pm = c.p_match(m)
            if pm is not None:
                ok.append((pm, m))
    if ok:
        pm, m = max(ok)
        if pm >= p.tau:
            return Decision(m, c.output(m), f"{m} 선택 (P={pm:.2f})")
    return _final_27b(c, ["C", "zs"])


def s7_route_cascade(c: Calls, p: Params) -> Decision:
    r = c.route()
    if p.kappa is not None and r.get("complexity") is not None and r["complexity"] >= p.kappa:
        return _final_27b(c, [])
    m = p.type_map.get(r.get("type"), "C")
    if _verified(c, m, p):
        return Decision(m, c.output(m), f"유형 {r.get('type')} → {m} 통과")
    return _final_27b(c, [m])


def s8_keep_best(c: Calls, p: Params) -> Decision:
    """사후 분석(004, 사전 등록 아님): S5처럼 C → 검증 실패 시 27B, 단 27B 결과를 무조건 쓰지 않고
    규칙을 통과한 출력 중 P(일치)가 높은 쪽을 남긴다 (27B가 잘리거나 틀릴 때 C를 지킴)."""
    if _verified(c, "C", p):
        return Decision("C", c.output("C"), "C 규칙·decider 통과")
    c.output("27b")
    cands = []
    for m in ("C", "27b"):
        if c.output(m) is not None and c.rule(m).passes(p.rho):
            pm = c.p_match(m)
            cands.append((pm if pm is not None else 0.0, m))
    if cands:
        pm, m = max(cands)
        return Decision(m, c.output(m), f"재처리 후 {m} 선택 (P={pm:.2f})")
    return _final_27b(c, ["C"])


POLICIES = {
    "S1_27b": single("27b"),
    "S2_C": single("C"),
    "S3_zs": single("zs"),
    "S4_rule": s4_rule_cascade,
    "S5_decider": s5_decider_cascade,
    "S6_selector": s6_selector,
    "S7_route": s7_route_cascade,
    "S8_keep_best": s8_keep_best,   # 사후 분석
}


class ReplayCalls:
    """기록(records.jsonl 한 줄)을 재생. 처음 부르는 단계만 비용(초)을 쌓는다."""

    def __init__(self, rec: dict):
        self.rec = rec
        self.steps: list[tuple[str, float]] = []
        self._seen: set[str] = set()

    def _pay(self, key: str, sec: float):
        if key not in self._seen:
            self._seen.add(key)
            self.steps.append((key, sec))

    def output(self, m):
        o = self.rec["outputs"][m]
        self._pay(f"model:{m}", o["latency_s"])
        return o["html"]

    def rule(self, m):
        o = self.rec["outputs"][m]
        self._pay(f"rule:{m}", o["rule_s"])
        return RuleResult(**o["rule"])

    def p_match(self, m):
        o = self.rec["outputs"][m]
        if o["html"] is None:
            return None
        self._pay(f"verify:{m}", o["verify_s"])
        return o["p_match"]

    def route(self):
        self._pay("route", self.rec["route_s"])
        return self.rec["route"]
