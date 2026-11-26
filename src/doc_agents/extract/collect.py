"""표마다 C·zs·27B 출력 + 규칙 검사 + decider 판단을 한 번씩 기록 (003 "실행·지연 측정 방식").

    # 1) 모델 출력 (workers 1, 지연 측정용): scripts/run_models.sh <세트>
    # 2) decider 서버를 띄운 상태에서
    uv run python -m doc_agents.extract.collect --set devx

→ runs/records/<세트>.jsonl. 이미 기록한 id는 건너뛴다(이어서 실행 가능).
"""
from __future__ import annotations

import argparse
import json
import time

from ko_table_vlm.data import load_manifest

from .decider import Decider
from .rules import check, table_html
from .sets import MODELS, SETS, model_run_dir, records_path


def load_preds(set_name: str, m: str) -> dict:
    path = model_run_dir(set_name, m) / "predictions.jsonl"
    return {p["id"]: p for p in map(json.loads, open(path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(SETS))
    a = ap.parse_args()
    cfg = SETS[a.set]
    rows = load_manifest(cfg["manifest"])
    preds = {m: load_preds(a.set, m) for m in MODELS}
    out = records_path(a.set)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    dec = Decider()
    with open(out, "a") as f:
        for r in rows:
            sid = r["id"]
            if sid in done:
                continue
            rec = {"id": sid, "image": r["image_path"], "outputs": {}}
            for m in MODELS:
                p = preds[m][sid]
                t0 = time.perf_counter()
                rule = check(p.get("output"), p.get("finish_reason"), cfg["pdfs"], sid)
                rule_s = time.perf_counter() - t0
                html = table_html(p.get("output"))
                pm, vs = dec.verify(r["image_path"], html) if html else (None, 0.0)
                rec["outputs"][m] = {"html": html, "finish_reason": p.get("finish_reason"),
                                     "latency_s": p["latency_s"], "rule": rule.to_dict(), "rule_s": rule_s,
                                     "p_match": pm, "verify_s": vs}
            rec["route"], rec["route_s"] = dec.route(r["image_path"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(sid, {m: (o["p_match"] and round(o["p_match"], 2)) for m, o in rec["outputs"].items()},
                  rec["route"]["type"], flush=True)


if __name__ == "__main__":
    main()
