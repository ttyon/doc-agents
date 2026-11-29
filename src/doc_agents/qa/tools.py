"""질의응답 에이전트의 도구: 문서 검색, 표 목록·미리보기, 표 추출(A 워크플로), 좌표 표, 계산기.

에이전트는 정답 표를 볼 수 없다. 표 내용은 오직 extract_table(A 워크플로 결과)로만 얻는다.
표 추출은 A에서 기록한 출력을 재생한다(records) — 같은 표를 다시 돌리지 않고, 지연은 기록된 값을 쓴다.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from ko_table_vlm.table import parse_table, to_grid

from ..extract.policies import POLICIES, Params, ReplayCalls
from ..extract.replay import PARAMS_PATH
from ..extract.sets import SETS, records_path

# 문서 제목·기관 (각 세트 SOURCES.md 기준)
DOCS = {
    "nabo_2025_fiscal": ("2025 대한민국 재정", "국회예산정책처"),
    "nabo_2026_budget_review": ("2026년도 예산안 심의결과", "국회예산정책처"),
    "kostat_2023_social_survey": ("2023년 사회조사 결과(복지, 사회참여, 여가, 소득과 소비, 노동)", "통계청"),
    "mohw_2022_health_workforce": ("2010-2020년 보건의료인력 실태조사", "보건복지부"),
    "mois_2024_local_budget_disclosure": ("지자체 예산 정보, 한눈에 알기 쉽게 공개한다", "행정안전부"),
    "kcs_2026_export_1trillion": ("대한민국 수출 1조 달러 돌파", "관세청"),
    "kcs_2026_health_food_safety": ("해외직구 건강식품 139개 안전성 분석", "관세청"),
    "mofe_2026q3_external_debt": ("2026년 3분기말 대외채권채무 동향", "재정경제부"),
    "moel_2026_08_labor_survey": ("2026년 8월 사업체노동력조사 및 2026년 4월 시도별 임금·근로시간조사 결과", "고용노동부"),
    "motie_2026_05_ict_trade": ("2026년 5월 정보통신산업(ICT) 수출입 동향", "산업통상부"),
    "motie_2026_05_ict_trade_b": ("2026년 5월 정보통신산업(ICT) 수출입 동향 (추가 쪽)", "산업통상부"),
    "motie_2026_08_trade": ("2026년 8월 수출입동향", "산업통상부"),
    "motie_2026_08_trade_b": ("2026년 8월 수출입동향 (앞부분)", "산업통상부"),
    "mafra_2026q1_kfood_export": ("2026년 1분기 케이-푸드 플러스(K-푸드+) 수출 동향", "농림축산식품부"),
    "mof_2025_kseafood_export": ("K-씨푸드 2025년 수출 33억 달러 돌파", "해양수산부"),
}
SPLITS = {"dev": ["devx"], "test": ["real", "real2", "real3"]}
ID_RE = re.compile(r"^(?P<doc>.+)_p(?P<page>\d{3})_t(?P<t>\d+)$")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def _terms(s: str) -> list[str]:
    """한국어 검색용: 공백·기호로 나눈 단어 + 한글 글자 2-gram."""
    words = re.findall(r"[0-9A-Za-z가-힣.%]+", _norm(s).lower())
    out = list(words)
    for w in words:
        if re.search(r"[가-힣]", w) and len(w) > 2:
            out += [w[i:i + 2] for i in range(len(w) - 1)]
    return out


class Corpus:
    """한 split(dev/test)의 문서 페이지와 표."""

    def __init__(self, split: str):
        import pypdfium2 as pdfium
        self.split = split
        self.tables: dict[str, dict] = {}
        self.pages: list[dict] = []
        for sn in SPLITS[split]:
            from ko_table_vlm.data import load_manifest
            for r in load_manifest(SETS[sn]["manifest"]):
                m = ID_RE.match(r["id"])
                self.tables[r["id"]] = {"set": sn, "doc": m["doc"], "page": int(m["page"]), "image": r["image_path"]}
            docs = {t["doc"] for t in self.tables.values() if t["set"] == sn}
            for doc in sorted(docs):
                pdf = pdfium.PdfDocument(str(Path(SETS[sn]["pdfs"]) / f"{doc}.pdf"))
                for i in range(len(pdf)):
                    self.pages.append({"doc": doc, "page": i + 1, "text": _norm(pdf[i].get_textpage().get_text_range())})
        # BM25
        self.tf = [Counter(_terms(p["text"])) for p in self.pages]
        self.dl = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.dl) / max(1, len(self.dl))
        df = Counter(t for c in self.tf for t in c)
        n = len(self.pages)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.page_tables = defaultdict(list)
        for tid, t in self.tables.items():
            self.page_tables[(t["doc"], t["page"])].append(tid)

    def search(self, query: str, k: int = 5) -> list[dict]:
        q = _terms(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.dl[i] / self.avgdl))
            scores.append(s)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{"doc": self.pages[i]["doc"], "doc_title": DOCS.get(self.pages[i]["doc"], ("", ""))[0],
                 "org": DOCS.get(self.pages[i]["doc"], ("", ""))[1], "page": self.pages[i]["page"],
                 "snippet": re.sub(r"\s+", " ", self.pages[i]["text"])[:200],
                 "tables": sorted(self.page_tables[(self.pages[i]["doc"], self.pages[i]["page"])])}
                for i in top if scores[i] > 0]

    def list_tables(self, doc: str) -> list[dict]:
        out = []
        for tid in sorted(t for t, v in self.tables.items() if v["doc"] == doc):
            p = next(p for p in self.pages if p["doc"] == doc and p["page"] == self.tables[tid]["page"])
            out.append({"table_id": tid, "page": p["page"], "page_start": re.sub(r"\s+", " ", p["text"])[:80]})
        return out

    def peek(self, table_id: str) -> dict:
        t = self.tables[table_id]
        p = next(p for p in self.pages if p["doc"] == t["doc"] and p["page"] == t["page"])
        return {"table_id": table_id, "doc_title": DOCS.get(t["doc"], ("", ""))[0],
                "page_text": re.sub(r"\s+", " ", p["text"])[:600],
                "tables_on_page": sorted(self.page_tables[(t["doc"], t["page"])])}


class Extractor:
    """표 추출 = A 워크플로 재생. policy: '003에서 고른 구성' 또는 'S1_27b'."""

    def __init__(self, corpus: Corpus, policy: str):
        self.corpus, self.policy = corpus, policy
        chosen = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
        self.params = Params(**chosen[policy]) if policy in chosen else Params()
        self.records = {}
        for sn in {t["set"] for t in corpus.tables.values()}:
            for l in open(records_path(sn)):
                r = json.loads(l)
                self.records[r["id"]] = r
        self.cache: dict[str, dict] = {}
        self.sim_sec = 0.0          # 재생한 추출 시간 합 (지연 계산용)

    def extract(self, table_id: str) -> dict:
        if table_id not in self.corpus.tables:
            return {"error": f"없는 표 id: {table_id}"}
        if table_id not in self.cache:
            c = ReplayCalls(self.records[table_id])
            d = POLICIES[self.policy](c, self.params)
            sec = sum(t for _, t in c.steps)
            self.sim_sec += sec
            self.cache[table_id] = {"html": d.html, "model": d.model, "sec": round(sec, 2)}
        e = self.cache[table_id]
        return {"table_id": table_id, "extracted_by": e["model"], "html": e["html"] or "(추출 실패)"}

    def grid(self, table_id: str) -> dict:
        if table_id not in self.cache:
            self.extract(table_id)
        h = self.cache.get(table_id, {}).get("html")
        t = parse_table(h) if h else None
        if t is None:
            return {"error": "표를 읽지 못함"}
        cells, nr, nc, _ = to_grid(t)
        return {"table_id": table_id, "rows": nr, "cols": nc,
                "cells": [f"[{c.r},{c.c}] {c.text}" for c in cells if c.text]}

    def cell(self, table_id: str, r: int, c: int) -> str | None:
        g = self.grid(table_id)
        if "error" in g:
            return None
        for line in g["cells"]:
            m = re.match(r"^\[(\d+),(\d+)\] (.*)$", line)
            if m and int(m[1]) == r and int(m[2]) == c:
                return m[3]
        return None


# --- 안전한 계산기: 숫자, + - * / **, 괄호, round/abs/min/max/sum 만 ---
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sum": lambda *a: sum(a)}


def calc(expr: str) -> dict:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"허용되지 않는 식: {ast.dump(n)[:80]}")
    expr = expr.replace(",", "") if re.fullmatch(r"[\d,.\s+\-*/()]+", expr) else expr
    if len(expr) > 300:
        return {"error": "식이 너무 김"}
    v = ev(ast.parse(expr, mode="eval"))
    return {"expr": expr, "value": round(v, 6) if isinstance(v, float) else v}

