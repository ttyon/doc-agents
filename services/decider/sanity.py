"""1단계: pplx-decider 동작 확인 (002 문서).

    cd services/decider && uv run python sanity.py   # runs/sanity/*.jsonl 필요 (scripts/prep_sanity.py)
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from decider_mlx import Decider, InputTooLong

ROOT = Path(__file__).resolve().parents[2]  # services/decider → 프로젝트 루트
MODEL = ROOT / "models/pplx-decider-v1.1-27b-4bit"
OUT = ROOT / "runs/sanity"

# 질문 문구는 configs/decider_questions.json 한 곳에서 관리 (워크플로 코드와 공유, 002에서 고정)
_Q = json.loads((Path(__file__).resolve().parents[2] / "configs/decider_questions.json").read_text())
VERIFY, ROUTE, COMPLEXITY = _Q["verify"], _Q["route"], _Q["complexity"]


def auroc(scores_pos: list[float], scores_neg: list[float]) -> float:
    """P(양성 점수 > 음성 점수). 동점은 0.5."""
    if not scores_pos or not scores_neg:
        return float("nan")
    win = sum((p > n) + 0.5 * (p == n) for p in scores_pos for n in scores_neg)
    return win / (len(scores_pos) * len(scores_neg))


def spearman(x: list[float], y: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx_, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx_) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx_) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else float("nan")


def run_rows(model: Decider, rows: list[dict], label: str) -> tuple[list[float | None], dict]:
    """질문 1개짜리 row들의 P(true) (noul) 또는 확률 목록. 입력 초과는 None."""
    ok, idx, skipped = [], [], 0
    for i, r in enumerate(rows):
        try:
            model.prepare(r)
            ok.append(r)
            idx.append(i)
        except InputTooLong:
            skipped += 1
    t0 = time.perf_counter()
    probs = model.predict(ok, batch_size=4, token_budget=12288) if ok else []
    dt = time.perf_counter() - t0
    out: list = [None] * len(rows)
    for i, p in zip(idx, probs):
        out[i] = p
    stat = {"n": len(rows), "run": len(ok), "too_long": skipped, "sec": round(dt, 1),
            "sec_per_decision": round(dt / max(1, len(ok)), 3)}
    print(f"[{label}] {stat}", flush=True)
    return out, stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="빠른 확인용: 각 세트 앞부분만")
    a = ap.parse_args()
    report: dict = {}

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model = Decider.from_pretrained(MODEL)
    report["load_sec"] = round(time.perf_counter() - t0, 1)
    report["weights_gb"] = round(mx.get_active_memory() / 1e9, 2)
    print("load", report["load_sec"], "s,", report["weights_gb"], "GB", flush=True)

    # 1) 텍스트만 넣은 짧은 판단 — 모델 카드 예시와 같은 형태
    q = {"type": "noul", "instructions": "Does the customer want a refund?"}
    model.decide("I was charged twice for my order last week.", {"x": q})  # 첫 호출(컴파일) 제외
    t0 = time.perf_counter()
    for _ in range(5):
        r = model.decide("I was charged twice for my order last week.", {"x": q})
    report["text_only_sec"] = round((time.perf_counter() - t0) / 5, 3)
    report["text_only_answer"] = r["x"]
    print("text-only", report["text_only_sec"], "s", r["x"], flush=True)

    real = [json.loads(l) for l in open(OUT / "real.jsonl")]
    real = [r for r in real if r["html"]]  # 파싱 불가 출력은 규칙 검사로 걸러지므로 판별 대상 아님
    corrupt = [json.loads(l) for l in open(OUT / "corrupt.jsonl")]
    if a.limit:
        real, corrupt = real[: a.limit], corrupt[: a.limit]

    # 2) 통제된 오류: 원본 vs 한 군데 바꾼 버전
    rows = [{"state": c[k], "question": VERIFY, "images": [c["image"]]} for c in corrupt for k in ("orig", "bad")]
    probs, report["corrupt_timing"] = run_rows(model, rows, "corrupt")
    by_kind: dict = {}
    with open(OUT / "corrupt_scored.jsonl", "w") as f:
        for i, c in enumerate(corrupt):
            po, pb = probs[2 * i], probs[2 * i + 1]
            if po is None or pb is None:
                continue
            c2 = {k: c[k] for k in ("id", "kind", "change")} | {"p_orig": po[1], "p_bad": pb[1]}
            f.write(json.dumps(c2, ensure_ascii=False) + "\n")
            by_kind.setdefault(c["kind"], []).append(c2)
    report["corrupt"] = {}
    for kind, xs in by_kind.items():
        report["corrupt"][kind] = {
            "n": len(xs),
            "pair_acc": round(sum(x["p_orig"] > x["p_bad"] for x in xs) / len(xs), 3),
            "auroc": round(auroc([x["p_orig"] for x in xs], [x["p_bad"] for x in xs]), 3),
            "mean_p_orig": round(sum(x["p_orig"] for x in xs) / len(xs), 3),
            "mean_p_bad": round(sum(x["p_bad"] for x in xs) / len(xs), 3),
        }
    print(json.dumps(report["corrupt"], ensure_ascii=False), flush=True)

    # 3) 실제 2B 출력: P(일치) vs 27B 출력과의 TEDS
    rows = [{"state": r["html"], "question": VERIFY, "images": [r["image"]]} for r in real]
    probs, report["real_timing"] = run_rows(model, rows, "real")
    scored = []
    with open(OUT / "real_scored.jsonl", "w") as f:
        for r, p in zip(real, probs):
            if p is None:
                continue
            x = {k: r[k] for k in ("id", "system", "finish_reason", "grid_ok", "teds_vs_27b")} | {"p_match": p[1]}
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            scored.append(x)
    report["real"] = {"n": len(scored),
                      "spearman_p_vs_teds": round(spearman([x["p_match"] for x in scored],
                                                           [x["teds_vs_27b"] for x in scored]), 3)}
    for th in (0.95, 0.98):
        good = [x["p_match"] for x in scored if x["teds_vs_27b"] >= th]
        bad = [x["p_match"] for x in scored if x["teds_vs_27b"] < th]
        report["real"][f"auroc_teds{th}"] = {"good": len(good), "bad": len(bad), "auroc": round(auroc(good, bad), 3)}
    print(json.dumps(report["real"], ensure_ascii=False), flush=True)

    # 4) 라우팅·복잡도 질문: 표마다 1회 (이미지만), 눈으로 확인용
    images = sorted({r["image"] for r in real})
    t0 = time.perf_counter()
    with open(OUT / "route.jsonl", "w") as f:
        for img in images:
            ans = model.decide("A table image from a Korean public-sector document.",
                               {"route": ROUTE, "complexity": COMPLEXITY}, images=[img])
            f.write(json.dumps({"image": Path(img).name, "route": ans["route"]["choice"],
                                "route_conf": round(ans["route"]["confidence"], 3),
                                "complexity": round(ans["complexity"]["score"], 2)}, ensure_ascii=False) + "\n")
    report["route_sec_per_table"] = round((time.perf_counter() - t0) / max(1, len(images)), 3)
    report["peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("DONE peak", report["peak_gb"], "GB")


if __name__ == "__main__":
    main()
