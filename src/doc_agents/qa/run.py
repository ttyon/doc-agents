"""질의응답 실행·채점.

    uv run python -m doc_agents.qa.run --split dev --mode M3 --extract S5_decider --tag M3_S5
    uv run python -m doc_agents.qa.run --split dev --summary          # 실행한 구성들 비교표

결과: runs/qa/<split>__<tag>/results.jsonl, traces/<qid>.jsonl, summary.json (이어서 실행 가능)
채점: 정답 = |답 − 정답| ≤ tol / 근거 표 = 근거에 정답 표 중 하나라도 있음 / 지연 = LLM + 표 추출(재생) + decider
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from ..extract.sets import ROOT
from .agents import System, dumps_trace, summarize_trace
from .claude_llm import BudgetExceeded, ClaudeLLM, CostTracker
from .llm import LLM
from .tools import Corpus

QA_DIR = ROOT / "data/qa"
OUT = ROOT / "runs/qa"


def score(q: dict, final: dict) -> dict:
    a = final.get("answer") if isinstance(final, dict) else None
    try:
        a = float(a) if a is not None else None
    except (TypeError, ValueError):
        a = None
    ev = final.get("evidence") if isinstance(final, dict) else None
    ev_tables = {e.get("table_id") for e in ev or [] if isinstance(e, dict)}
    return {"pred": a, "correct": a is not None and abs(a - q["answer"]) <= q["tol"],
            "answered": a is not None, "evidence_hit": bool(ev_tables & set(q["tables"])),
            "error": final.get("error") if isinstance(final, dict) else "bad_output"}


def make_llm(kind: str, model: str, effort: str, budget: float | None):
    """에이전트 두뇌: local = llm-serving 27B, claude = Claude API (예산 초과 시 멈춤)."""
    if kind == "local":
        return LLM(), None
    tracker = CostTracker(budget_usd=budget)
    return ClaudeLLM(model=model, effort=effort, tracker=tracker), tracker


def run(split: str, mode: str, extract: str, tag: str, limit: int, single_steps: int = 16,
        llm_kind: str = "local", claude_model: str = "claude-opus-5-5", effort: str = "medium",
        budget: float | None = None, ids: str = ""):
    qs = [json.loads(l) for l in open(QA_DIR / f"{split}.jsonl")][: limit or None]
    if ids:
        keep = set(ids.split(","))
        qs = [q for q in qs if q["qid"] in keep]
    out = OUT / f"{split}__{tag}"
    (out / "traces").mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = {json.loads(l)["qid"] for l in open(res_path)} if res_path.exists() else set()
    corpus = Corpus(split)
    llm, tracker = make_llm(llm_kind, claude_model, effort, budget)
    system = System(corpus, mode, extract, llm=llm, single_steps=single_steps)
    with open(res_path, "a") as f:
        for q in qs:
            if q["qid"] in done:
                continue
            usd0 = tracker.usd if tracker else 0.0
            try:
                final, trace = system.run(q["question"])
            except BudgetExceeded as e:
                print(f"중단: {e}", flush=True)
                break
            except Exception as e:  # noqa: BLE001  한 문항 실패가 전체를 멈추지 않게
                final, trace = {"error": f"{type(e).__name__}: {e}"}, None
            s = score(q, final)
            t = summarize_trace(trace) if trace else {}
            if tracker:
                t["usd"] = round(tracker.usd - usd0, 4)
            row = {"qid": q["qid"], "type": q["type"], "gold": q["answer"], **s, "final": final, **t,
                   "latency": round(t.get("llm_sec", 0) + t.get("extract_sec", 0) + t.get("decider_sec", 0), 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if trace:
                (out / "traces" / f"{q['qid']}.jsonl").write_text(dumps_trace(trace) + "\n")
            print(f"{q['qid']} {q['type']} {'O' if s['correct'] else 'X'} pred={s['pred']} gold={q['answer']} "
                  f"llm={t.get('llm_calls')} {row['latency']}s" + (f" ${t['usd']:.3f} (누적 ${tracker.usd:.2f})" if tracker else ""), flush=True)
    (out / "config.json").write_text(json.dumps({"mode": mode, "extract": extract, "split": split, "llm": llm_kind,
                                                 "model": claude_model if llm_kind == "claude" else "Qwen3.8-27B-4bit",
                                                 "effort": effort if llm_kind == "claude" else None,
                                                 "usd_total": round(tracker.usd, 4) if tracker else 0.0}, ensure_ascii=False))
    summarize(split)


def summarize(split: str):
    rows_all = {}
    for d in sorted(OUT.glob(f"{split}__*")):
        p = d / "results.jsonl"
        rows = [json.loads(l) for l in open(p)] if p.exists() else []
        if rows:   # 아직 시작만 한 실행(빈 결과)은 건너뜀
            rows_all[d.name.split("__", 1)[1]] = rows
    table = {}
    for tag, rows in rows_all.items():
        n = len(rows)
        by_type = {}
        for t in sorted({r["type"] for r in rows}):
            rs = [r for r in rows if r["type"] == t]
            by_type[t] = round(sum(r["correct"] for r in rs) / len(rs), 3)
        lat = sorted(r["latency"] for r in rows)
        table[tag] = {"n": n, "acc": round(sum(r["correct"] for r in rows) / n, 3), "by_type": by_type,
                      "evidence_hit": round(sum(r["evidence_hit"] for r in rows) / n, 3),
                      "answered": round(sum(r["answered"] for r in rows) / n, 3),
                      "lat_mean": round(statistics.mean(lat), 1), "lat_p50": lat[n // 2],
                      "llm_calls": round(statistics.mean(r.get("llm_calls", 0) for r in rows), 1),
                      "tokens_in": round(statistics.mean(r.get("tokens_in", 0) for r in rows)),
                      "orch_tokens_in": round(statistics.mean(r.get("orchestrator_tokens_in", 0) for r in rows)),
                      "errors": sum(bool(r.get("error")) for r in rows),
                      "usd_per_q": round(statistics.mean(r.get("usd", 0.0) for r in rows), 4),
                      "usd_total": round(sum(r.get("usd", 0.0) for r in rows), 3)}
        print(f"{tag:16s} 정답 {table[tag]['acc']:.3f} {by_type} | 근거표 {table[tag]['evidence_hit']:.2f} | "
              f"지연 {table[tag]['lat_mean']}s | LLM {table[tag]['llm_calls']}회 | 입력토큰 {table[tag]['tokens_in']} "
              f"(지휘 {table[tag]['orch_tokens_in']}) | 오류 {table[tag]['errors']}"
              + (f" | ${table[tag]['usd_per_q']:.3f}/문항 (합 ${table[tag]['usd_total']:.2f})" if table[tag]["usd_total"] else ""))
    (OUT / f"summary_{split}.json").write_text(json.dumps(table, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--mode", choices=["M1", "M2", "M3"])
    ap.add_argument("--extract", default="S5_decider")
    ap.add_argument("--tag")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--single-steps", type=int, default=16, help="M1 최대 모델 호출 (008 사후 분석용)")
    ap.add_argument("--llm", choices=["local", "claude"], default="local", help="에이전트 두뇌")
    ap.add_argument("--claude-model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--budget-usd", type=float, default=None, help="이 실행의 Claude 비용 상한 (넘으면 멈춤)")
    ap.add_argument("--ids", default="", help="쉼표로 구분한 qid만")
    a = ap.parse_args()
    if a.summary:
        summarize(a.split)
    else:
        if a.llm == "claude" and a.budget_usd is None:
            ap.error("--llm claude 는 --budget-usd 가 필요하다 (비용 상한 없이 돌리지 않음)")
        run(a.split, a.mode, a.extract, a.tag or f"{a.mode}_{a.extract}", a.limit, a.single_steps,
            a.llm, a.claude_model, a.effort, a.budget_usd, a.ids)


if __name__ == "__main__":
    main()
