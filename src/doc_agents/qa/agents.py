"""역할 정의: 지휘·탐색·계산 에이전트, 검토기(규칙 + decider), 단일 에이전트 (006).

구성:
  M1 단일 에이전트   — 27B 하나가 모든 도구를 직접 사용, 검토 없음
  M2 멀티(검토 없음) — 지휘 + 탐색 + 계산
  M3 멀티(전체)      — M2 + 검토기
추출 정책(extract_policy)을 바꿔 "M3 + 27B 단독 추출"도 만든다.
"""
from __future__ import annotations

import json
import time

from ..extract.decider import Decider
from .agent import Agent, Tool, Trace
from .llm import LLM
from .tools import Corpus, Extractor, calc

FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": ["number", "null"], "description": "최종 숫자 답 (못 찾으면 null)"},
        "unit": {"type": "string"},
        "expr": {"type": "string", "description": "계산식 (조회만 했으면 그 값)"},
        "evidence": {"type": "array", "items": {"type": "object", "properties": {
            "table_id": {"type": "string"}, "r": {"type": "integer"}, "c": {"type": "integer"}}}},
    },
    "required": ["answer", "evidence"],
}

RULES = """규칙:
- 숫자는 반드시 표에서 읽는다. 기억이나 추측으로 숫자를 만들지 않는다.
- 표의 '△'는 음수(감소)를 뜻한다. 괄호 안 숫자는 보통 증감률이다.
- 계산은 calc 도구로만 한다. 증감률(%) = (나중 값 − 이전 값) / 이전 값 × 100, 소수 첫째 자리까지 반올림.
- 근거(evidence)에는 답에 쓴 셀의 표 id와 [행,열] 좌표를 모두 적는다.
- 같은 항목이 여러 표에 있을 수 있다. 질문의 단위·시점·범위(예: 당월/누적, 연간/월별)와 맞는 표와 열을 고른다.
- 질문이 단위를 정하면 그 단위로 답한다. 표의 단위가 다르면 calc로 환산한다 (예: 백만 달러 → 억 달러는 ÷100). '표에 적힌 숫자 그대로'라고 하면 표의 숫자를 그대로 답한다.
- 표의 단위는 페이지 텍스트의 '(단위: …)'나 열 이름에서 확인한다 (peek_table)."""


def normalize_expr(expr: str) -> str | None:
    """설명이 섞인 식에서 계산 가능한 부분만: '=' 앞, 천 단위 쉼표 제거, △ → -, 괄호 밖 한글 설명 제거."""
    import re
    e = str(expr).split("=")[0]
    e = e.replace("△", "-").replace("−", "-").replace("×", "*").replace("÷", "/")
    e = re.sub(r"(?<=\d),(?=\d{3})", "", e)
    e = re.sub(r"\([^()]*[가-힣][^()]*\)", "", e)       # (표 원문 그대로) 같은 설명 괄호
    e = re.sub(r"[가-힣:'\[\]%]+.*$", "", e) if re.match(r"^\s*[-\d(]", e) else ""
    e = e.strip()
    return e if re.fullmatch(r"[\d\s.+\-*/()]+", e or "") and re.search(r"\d", e) else None


class System:
    """질문 하나를 푸는 구성. run(question) → (최종 답 dict, trace)."""

    def __init__(self, corpus: Corpus, mode: str, extract_policy: str, llm: LLM | None = None, single_steps: int = 16):
        assert mode in ("M1", "M2", "M3")
        self.single_steps = single_steps
        self.corpus, self.mode = corpus, mode
        self.llm = llm or LLM()
        self.extract_policy = extract_policy

    # --- 공통 도구 ---
    def _base_tools(self, ex: Extractor, trace: Trace) -> dict[str, Tool]:
        def extract_table(table_id: str):
            before = ex.sim_sec
            out = ex.extract(table_id)
            if ex.sim_sec > before:
                trace.add("extractor", "extract", table_id=table_id, model=out.get("extracted_by"),
                          sim_sec=round(ex.sim_sec - before, 2))
            return {k: v for k, v in out.items() if k != "html"} | {"note": "get_table로 셀 좌표와 내용을 본다"}
        S = lambda **p: {"type": "object", "properties": p, "required": list(p)}
        return {
            "search_pages": Tool("search_pages", "문서 페이지를 검색한다. 페이지 앞부분과 그 페이지의 표 id를 돌려준다.",
                                 S(query={"type": "string"}), lambda query: self.corpus.search(query, 5)),
            "list_tables": Tool("list_tables", "문서(doc) 안의 표 id 목록", S(doc={"type": "string"}),
                                lambda doc: self.corpus.list_tables(doc)),
            "peek_table": Tool("peek_table", "표가 있는 페이지의 텍스트 일부 (맞는 표인지 확인용, 정확한 숫자는 get_table로)",
                               S(table_id={"type": "string"}), lambda table_id: self.corpus.peek(table_id)),
            "extract_table": Tool("extract_table", "표 이미지를 읽어 구조화한다 (시간이 걸리므로 필요한 표만)",
                                  S(table_id={"type": "string"}), extract_table),
            "get_table": Tool("get_table", "추출된 표를 '[행,열] 텍스트' 목록으로 본다", S(table_id={"type": "string"}),
                              lambda table_id: ex.grid(table_id)),
            "calc": Tool("calc", "산술식 계산 (숫자, + - * / ** 괄호, round abs min max sum)", S(expr={"type": "string"}),
                         lambda expr: calc(expr)),
        }

    # --- 검토기: 규칙 + pplx-decider ---
    def _review(self, ex: Extractor, trace: Trace, question: str, final: dict) -> dict:
        problems = []
        cells = []
        for e in final.get("evidence") or []:
            try:
                txt = ex.cell(e["table_id"], int(e["r"]), int(e["c"]))
            except Exception:  # noqa: BLE001
                txt = None
            if txt is None:
                problems.append(f"근거 셀 없음: {e}")
            cells.append({**e, "text": txt})
        if not cells:
            problems.append("근거 셀이 없다")
        expr_checked = None
        if final.get("expr"):
            # 버그 수정(008): 모델은 '21500 - 20320 = 1180', '6,049 (표 원문 그대로)', '△11,455'처럼 설명이 섞인 식을 낸다.
            # '=' 앞만 쓰고 숫자 표기를 정리해 계산해 보고, 그래도 못 읽으면 맞다/틀리다 판단하지 않는다(되돌리지 않음).
            e = normalize_expr(final["expr"])
            try:
                v = calc(e)["value"] if e else None
            except Exception:  # noqa: BLE001
                v = None
            if v is not None and final.get("answer") is not None:
                expr_checked = abs(v - float(final["answer"])) <= 0.051
                if not expr_checked:
                    problems.append(f"계산식 결과 {v} ≠ 답 {final['answer']}")
        p_support = None
        if not problems:
            t0 = time.perf_counter()
            ans, dt = Decider().ask(
                {"question": question, "answer": final.get("answer"), "unit": final.get("unit"),
                 "expression": final.get("expr"), "evidence_cells": cells},
                {"s": {"type": "noul", "instructions": "Do the evidence cells (taken from the table) and the expression "
                       "correctly answer the question? Check that the cells are the ones the question asks about "
                       "(right row, right column, right period) and that the arithmetic matches the question."}})
            p_support = ans["s"]["noul"] if "s" in ans else None
            trace.add("reviewer", "decider", p_support=p_support, sec=round(dt, 3))
            if p_support is not None and p_support < 0.5:
                problems.append(f"decider: 근거가 질문에 맞지 않을 가능성 (P={p_support:.2f})")
        out = {"ok": not problems, "p_support": p_support, "problems": problems, "expr_checked": expr_checked}
        trace.add("reviewer", "review", **out)
        return out

    # --- 실행 ---
    def run(self, question: str) -> tuple[dict, Trace]:
        trace = Trace()
        ex = Extractor(self.corpus, self.extract_policy)
        base = self._base_tools(ex, trace)
        if self.mode == "M1":
            agent = Agent("single", f"너는 정부 문서의 표에서 숫자 질문에 답하는 에이전트다. 도구로 문서를 찾고, 표를 추출해 읽고, 계산한다.\n{RULES}\n"
                          "끝나면 report로 최종 답을 낸다.", list(base.values()), self.llm, max_steps=self.single_steps,
                          report_schema=FINAL_SCHEMA)
            final = agent.run(question, trace)
        else:
            final = self._run_multi(question, ex, base, trace)
        trace.add("system", "end", sim_extract_sec=round(ex.sim_sec, 2))
        return final, trace

    def _run_multi(self, question, ex, base, trace) -> dict:
        finder = Agent("finder", "너는 문서 탐색 담당이다. 질문에 답하는 데 필요한 표를 찾는다. search_pages, list_tables, peek_table로 "
                       "맞는 문서·페이지·표를 확인하고, 후보 표 id와 이유를 report한다. 표의 숫자를 읽거나 계산하지 않는다.",
                       [base["search_pages"], base["list_tables"], base["peek_table"]], self.llm, max_steps=6,
                       report_schema={"type": "object", "properties": {"tables": {"type": "array", "items": {"type": "object", "properties": {
                           "table_id": {"type": "string"}, "why": {"type": "string"}}}}, "note": {"type": "string"}}})
        calculator = Agent("calculator", f"너는 계산 담당이다. 주어진 표(get_table)에서 필요한 셀을 찾아 calc로 계산한다.\n{RULES}\n"
                           "결과를 report한다: value, unit, expr, cells(table_id, r, c, text).",
                           [base["get_table"], base["calc"]], self.llm, max_steps=6,
                           report_schema={"type": "object", "properties": {"value": {"type": ["number", "null"]}, "unit": {"type": "string"},
                                          "expr": {"type": "string"}, "cells": {"type": "array"}, "note": {"type": "string"}}})

        def ask_finder(task: str):
            trace.add("orchestrator", "delegate", to="finder", task=task[:200])
            return finder.run(task, trace)

        def ask_calculator(task: str, table_ids: list[str]):
            trace.add("orchestrator", "delegate", to="calculator", task=task[:200], table_ids=table_ids)
            for t in table_ids:
                base["extract_table"].fn(t)
            return calculator.run(f"{task}\n사용할 표: {', '.join(table_ids)}", trace)

        reviews = {"n": 0}

        def ask_reviewer(answer: float | None, unit: str = "", expr: str = "", evidence: list | None = None):
            reviews["n"] += 1
            if reviews["n"] > 3:
                return {"error": "검토는 최대 3번 — 지금 답으로 report하라"}
            return self._review(ex, trace, question, {"answer": answer, "unit": unit, "expr": expr, "evidence": evidence or []})

        S = lambda **p: {"type": "object", "properties": p, "required": list(p)}
        tools = [
            Tool("ask_finder", "탐색 에이전트에게 필요한 표 찾기를 맡긴다", S(task={"type": "string"}), ask_finder),
            base["extract_table"],
            Tool("ask_calculator", "계산 에이전트에게 표에서 값 읽기·계산을 맡긴다",
                 S(task={"type": "string"}, table_ids={"type": "array", "items": {"type": "string"}}), ask_calculator),
        ]
        review_note = ""
        if self.mode == "M3":
            tools.append(Tool("ask_reviewer", "최종 답 후보를 검토기에게 확인받는다 (근거 셀·계산식·질문과의 일치)",
                              {"type": "object", "properties": FINAL_SCHEMA["properties"], "required": ["answer", "evidence"]},
                              ask_reviewer))
            review_note = "report 전에 ask_reviewer로 확인받고, 문제가 있으면 고쳐서 다시 확인받는다 (최대 2번 다시 시도)."
        orch = Agent("orchestrator", "너는 지휘 에이전트다. 질문을 나누어 탐색 에이전트(ask_finder)에게 표 찾기를, 계산 에이전트(ask_calculator)에게 "
                     f"값 읽기·계산을 맡기고, 결과를 모아 최종 답을 report한다. 직접 숫자를 만들지 않는다.\n{RULES}\n{review_note}",
                     tools, self.llm, max_steps=12, report_schema=FINAL_SCHEMA)
        return orch.run(question, trace)


def summarize_trace(trace: Trace) -> dict:
    ev = trace.events
    llm = [e for e in ev if e["kind"] == "llm"]
    return {"llm_calls": len(llm), "tokens_in": sum(e["tokens_in"] for e in llm),
            "tokens_out": sum(e["tokens_out"] for e in llm), "llm_sec": round(sum(e["sec"] for e in llm), 2),
            "orchestrator_tokens_in": sum(e["tokens_in"] for e in llm if e["agent"] in ("orchestrator", "single")),
            "extract_sec": next((e["sim_extract_sec"] for e in ev if e["kind"] == "end"), 0.0),
            "decider_sec": round(sum(e.get("sec", 0) for e in ev if e["kind"] == "decider"), 2),
            "tool_calls": sum(e["kind"] == "tool" for e in ev),
            "cache_read": sum(e.get("cache_read", 0) for e in llm),
            "delegations": sum(e["kind"] == "delegate" for e in ev),
            "reviews": sum(e["kind"] == "review" for e in ev)}


def dumps_trace(trace: Trace) -> str:
    return "\n".join(json.dumps(e, ensure_ascii=False) for e in trace.events)
