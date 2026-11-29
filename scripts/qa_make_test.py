"""B2 test 질문 자동 생성 (조회 L, 같은 행 두 값 차이 C). seed 고정, 사람이 검토 후 걸러낸다.

    uv run python scripts/qa_make_test.py > data/qa/test_auto.jsonl

- 셀이 숫자 하나인 것만 (괄호 증감 섞인 셀 제외), △는 음수
- (문서, 행 이름 경로, 열 헤더 경로)가 test 전체에서 유일한 셀만 → 질문이 한 셀만 가리키게
"""
import json
import random
import re
from collections import defaultdict

from ko_table_vlm.data import load_manifest
from ko_table_vlm.table import parse_table, to_grid

from doc_agents.extract.sets import SETS
from doc_agents.qa.tools import DOCS, SPLITS

ONE = re.compile(r"^[△+-]?\d[\d,]*(\.\d+)?$")


def val(s: str) -> float:
    neg = s.startswith("△") or s.startswith("-")
    return (-1 if neg else 1) * float(s.lstrip("△+-").replace(",", ""))


def is_num(s): return bool(re.fullmatch(r"[\s△+\-\d,.()\[\]%p]+", s or "")) and bool(re.search(r"\d", s or ""))


def is_label(s): return bool(s) and s.strip() not in ("-", "–", "…") and not is_num(s)


TIME = re.compile(r"(19|20)\d\d|’\d\d|'\d\d|\d+월|\d/4")


def cands():
    out = []
    for sn in SPLITS["test"]:
        for r in load_manifest(SETS[sn]["manifest"]):
            t = parse_table(r["html"])
            cells, nr, nc, ok = to_grid(t)
            if not ok:
                continue
            g = {}
            for c in cells:
                for dr in range(c.rowspan):
                    for dc in range(c.colspan):
                        g[(c.r + dr, c.c + dc)] = c
            hb = next((i for i in range(nr) if sum(is_num(g[(i, j)].text) for j in range(nc)) >= nc / 2), None)
            if not hb:
                continue   # 헤더 행이 없으면(첫 행부터 숫자) 열 이름을 만들 수 없음
            doc = r["id"].rsplit("_p", 1)[0]
            for i in range(hb, nr):
                rp = " ".join(dict.fromkeys(g[(i, j)].text for j in range(nc) if is_label(g[(i, j)].text)))
                if not rp:
                    continue
                for j in range(nc):
                    c = g[(i, j)]
                    if c.r != i or c.c != j or not ONE.match(c.text):
                        continue
                    cp = " ".join(dict.fromkeys(g[(h, j)].text for h in range(hb) if is_label(g[(h, j)].text)))
                    if cp:
                        out.append({"set": sn, "doc": doc, "table": r["id"], "row": i, "col": j, "rp": rp, "cp": cp,
                                    "text": c.text, "v": val(c.text)})
    return out


def main():
    rng = random.Random(0)
    cs = cands()
    key = defaultdict(int)
    for c in cs:
        key[(c["doc"], c["rp"], c["cp"])] += 1
    cs = [c for c in cs if key[(c["doc"], c["rp"], c["cp"])] == 1]
    by_table = defaultdict(list)
    for c in cs:
        by_table[c["table"]].append(c)
    tables = sorted(by_table)
    rng.shuffle(tables)
    qs, used_docs = [], defaultdict(int)
    for tid in tables:
        cs_t = by_table[tid]
        doc = cs_t[0]["doc"]
        title, org = DOCS[doc]
        if used_docs[doc] >= 8:
            continue
        c = rng.choice(cs_t)
        qs.append({"type": "L", "question": f"{org}의 「{title}」에서, '{c['rp']}'의 '{c['cp']}' 값은 얼마인가? (표에 적힌 숫자 그대로)",
                   "answer": c["v"], "tables": [tid], "expr": c["text"], "cells": [[c["row"], c["col"]]]})
        used_docs[doc] += 1
        rows = defaultdict(list)
        for x in cs_t:
            if TIME.search(x["cp"]):
                rows[x["row"]].append(x)
        pairs = [sorted(v, key=lambda x: x["col"])[:2] for v in rows.values() if len(v) >= 2]
        pairs = [p for p in pairs if p[0]["cp"] != p[1]["cp"]]
        if pairs and used_docs[doc] < 8:
            a, b = rng.choice(pairs)
            qs.append({"type": "C", "question": f"{org}의 「{title}」에서, '{a['rp']}'의 '{b['cp']}' 값은 '{a['cp']}' 값보다 얼마나 큰가? "
                       "(작으면 음수, 소수 둘째 자리에서 반올림)", "answer": round(b["v"] - a["v"], 1), "tables": [tid],
                       "expr": f"({b['text']}) - ({a['text']})", "cells": [[a["row"], a["col"]], [b["row"], b["col"]]]})
            used_docs[doc] += 1
    for i, q in enumerate(qs):
        q["qid"] = f"test{i + 1:02d}"
        q["tol"] = 0.051 if isinstance(q["answer"], float) and q["answer"] != int(q["answer"]) else 0.5
        print(json.dumps(q, ensure_ascii=False))


if __name__ == "__main__":
    main()
