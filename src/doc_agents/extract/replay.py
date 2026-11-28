"""기록 재생: 구성별 정확도·지연 계산, dev에서 기준값 탐색 (003).

    # dev: 기준값 탐색 → configs/extract_params.json (003 규칙으로 고름)
    uv run python -m doc_agents.extract.replay grid --set devx
    # 고정된 기준값으로 구성 비교 (테스트 세트는 A4에서 한 번만)
    uv run python -m doc_agents.extract.replay eval --sets real real2 real3
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections import defaultdict

from ko_table_vlm.data import load_manifest
from ko_table_vlm.metrics import score_prediction
from ko_table_vlm.table import parse_table

from .policies import POLICIES, Params, ReplayCalls
from .sets import ROOT, SETS, records_path

PARAMS_PATH = ROOT / "configs/extract_params.json"
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
RHOS = [0.8, 0.9, 0.95]
KAPPAS = [None, 2.0, 2.5, 3.0]


def load(set_name: str) -> tuple[list[dict], dict]:
    recs = [json.loads(l) for l in open(records_path(set_name))]
    gold = {r["id"]: r["html"] for r in load_manifest(SETS[set_name]["manifest"])}
    return recs, gold


class Scorer:
    """(id, 모델) 출력 점수는 한 번만 계산."""

    def __init__(self, gold: dict):
        self.gold, self.cache = gold, {}

    def __call__(self, sid: str, html: str | None) -> dict:
        key = (sid, html)
        if key not in self.cache:
            s = score_prediction(None, self.gold[sid], pred_table=parse_table(html) if html else None)
            self.cache[key] = {"teds": s.teds, "teds_s": s.teds_s, "cer": s.cer}
        return self.cache[key]


def run_policy(name: str, recs: list[dict], score: Scorer, p: Params) -> dict:
    rows = []
    for rec in recs:
        c = ReplayCalls(rec)
        d = POLICIES[name](c, p)
        s = score(rec["id"], d.html)
        rows.append({"id": rec["id"], "model": d.model, "reason": d.reason, **s,
                     "latency": sum(t for _, t in c.steps), "steps": [k for k, _ in c.steps],
                     "called_27b": any(k == "model:27b" for k, _ in c.steps)})
    return {"rows": rows, **summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    lat = sorted(r["latency"] for r in rows)
    q = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))]
    return {"n": len(rows), "teds": statistics.mean(r["teds"] for r in rows),
            "teds_s": statistics.mean(r["teds_s"] for r in rows), "cer": statistics.mean(r["cer"] for r in rows),
            "lat_mean": statistics.mean(lat), "lat_p50": q(0.5), "lat_p90": q(0.9),
            "rate_27b": sum(r["called_27b"] for r in rows) / len(rows),
            "verify_calls": sum(sum(k.startswith("verify") for k in r["steps"]) for r in rows),
            "picked": dict(sorted(defaultdict(int, {m: sum(r["model"] == m for r in rows)
                                                   for m in {r["model"] for r in rows}}).items()))}


def oracle(recs: list[dict], score: Scorer) -> dict:
    rows = []
    for rec in recs:
        best = max(rec["outputs"], key=lambda m: score(rec["id"], rec["outputs"][m]["html"])["teds"])
        s = score(rec["id"], rec["outputs"][best]["html"])
        rows.append({"id": rec["id"], "model": best, "reason": "oracle", **s, "latency": 0.0, "steps": [],
                     "called_27b": best == "27b"})
    return summarize(rows)


def learn_type_map(recs: list[dict], score: Scorer) -> dict:
    """S7: dev에서 표 유형별로 C·zs 중 평균 TEDS가 높은 쪽."""
    by = defaultdict(lambda: {"C": [], "zs": []})
    for rec in recs:
        t = rec["route"]["type"]
        for m in ("C", "zs"):
            by[t][m].append(score(rec["id"], rec["outputs"][m]["html"])["teds"])
    return {t: ("zs" if statistics.mean(v["zs"]) > statistics.mean(v["C"]) else "C") for t, v in by.items()}


def pick(cands: list[tuple[Params, dict]], target: float) -> tuple[Params, dict]:
    """003 규칙: TEDS ≥ target 중 평균 지연 최소, 없으면 TEDS 최대."""
    ok = [x for x in cands if x[1]["teds"] >= target]
    if ok:
        return min(ok, key=lambda x: (x[1]["lat_mean"], -x[1]["teds"]))
    return max(cands, key=lambda x: (x[1]["teds"], -x[1]["lat_mean"]))


def fmt(s: dict) -> str:
    return (f"TEDS {s['teds']:.3f} | 지연 {s['lat_mean']:.1f}s (p50 {s['lat_p50']:.1f}, p90 {s['lat_p90']:.1f}) "
            f"| 27B {s['rate_27b']:.0%} | 선택 {s['picked']}")


def cmd_grid(set_name: str):
    recs, gold = load(set_name)
    score = Scorer(gold)
    base = {n: run_policy(n, recs, score, Params()) for n in ("S1_27b", "S2_C", "S3_zs")}
    target = base["S1_27b"]["teds"] - 0.005
    out = {"set": set_name, "target_teds": target, "baselines": {}, "oracle": oracle(recs, score), "chosen": {}, "grid": {}}
    for n, s in base.items():
        out["baselines"][n] = {k: v for k, v in s.items() if k != "rows"}
        print(f"{n:12s} {fmt(s)}")
    o = out["oracle"]
    print(f"{'oracle':12s} TEDS {o['teds']:.3f} | 선택 {o['picked']}")
    type_map = learn_type_map(recs, score)
    print("S7 유형 → 모델:", type_map)
    space = {
        "S4_rule": [Params(rho=r) for r in RHOS],
        "S5_decider": [Params(tau=t, rho=r) for t, r in itertools.product(TAUS, RHOS)],
        "S6_selector": [Params(tau=t, rho=r) for t, r in itertools.product(TAUS, RHOS)],
        "S7_route": [Params(tau=t, rho=r, kappa=k, type_map=type_map) for t, r, k in itertools.product(TAUS, RHOS, KAPPAS)],
        "S8_keep_best": [Params(tau=t, rho=r) for t, r in itertools.product(TAUS, RHOS)],  # 사후 분석
    }
    for n, plist in space.items():
        cands = []
        for p in plist:
            s = run_policy(n, recs, score, p)
            cands.append((p, {k: v for k, v in s.items() if k != "rows"}))
        best_p, best_s = pick(cands, target)
        out["chosen"][n] = {"params": best_p.to_dict(), **best_s}
        out["grid"][n] = [{"params": p.to_dict(), **s} for p, s in cands]
        print(f"{n:12s} {fmt(best_s)}  ← {best_p.to_dict() | {'type_map': '…'} if n == 'S7_route' else best_p.to_dict()}")
    PARAMS_PATH.write_text(json.dumps({n: v["params"] for n, v in out["chosen"].items()}, ensure_ascii=False, indent=2))
    (ROOT / f"runs/grid_{set_name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("→", PARAMS_PATH)


def cmd_eval(sets: list[str], tag: str):
    chosen = json.loads(PARAMS_PATH.read_text())
    result = {"params": chosen, "sets": {}}
    all_rows = defaultdict(list)
    for sn in sets:
        recs, gold = load(sn)
        score = Scorer(gold)
        result["sets"][sn] = {"oracle": oracle(recs, score)}
        print(f"== {sn} ({len(recs)}표)")
        for n in POLICIES:
            p = Params(**chosen[n]) if n in chosen else Params()
            s = run_policy(n, recs, score, p)
            all_rows[n] += s["rows"]
            result["sets"][sn][n] = s
            print(f"  {n:12s} {fmt(s)}")
    result["combined"] = {n: summarize(rows) for n, rows in all_rows.items()}
    print("== 합산")
    for n, s in result["combined"].items():
        print(f"  {n:12s} {fmt(s)}")
    (ROOT / f"runs/eval_{tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid"); g.add_argument("--set", default="devx")
    e = sub.add_parser("eval"); e.add_argument("--sets", nargs="+", required=True); e.add_argument("--tag", default="test")
    a = ap.parse_args()
    if a.cmd == "grid":
        cmd_grid(a.set)
    else:
        cmd_eval(a.sets, a.tag)


if __name__ == "__main__":
    main()
