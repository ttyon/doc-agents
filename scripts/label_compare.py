"""devx 정답 라벨: Docling 초안 vs 27B 초안 비교 (ko-table-vlm 환경에서 실행).

    uv run --project ~/ttyon/study/ko-table-vlm python scripts/label_compare.py

- 두 초안이 같으면 labels/<id>.html을 확정본(DRAFT 표시 없음)으로 쓴다.
- 다르면 그대로 두고, 차이(행·열 수, 서로 다른 셀)를 review.md에 적는다 → 이미지를 보고 직접 고친다.
"""
import json
from pathlib import Path

from ko_table_vlm.metrics import teds
from ko_table_vlm.table import extract_table_html, normalize_html, parse_table, to_grid

ROOT = Path(__file__).resolve().parent.parent
DEVX = ROOT / "data/devx"
RUN = ROOT / "runs/draft27b__devx"
DRAFT = "<!-- DRAFT -->"


def grid_texts(t):
    cells, nr, nc, ok = to_grid(t)
    return {(c.r, c.c): (c.text, c.rowspan, c.colspan) for c in cells}, nr, nc, ok


def main():
    preds = {p["id"]: p for p in map(json.loads, open(RUN / "predictions.jsonl"))}
    lines, n_same, n_diff = [], 0, 0
    for lab in sorted((DEVX / "labels").glob("*.html")):
        sid = lab.stem
        text = lab.read_text()
        if not text.lstrip().startswith(DRAFT):
            continue  # 이미 확정
        d = parse_table(normalize_html(text) or "")
        p = preds.get(sid)
        if p is None:
            continue  # 27B 초안 아직 없음
        m = parse_table(normalize_html(extract_table_html(p["output"]) or "") or "") if p else None
        if d is not None and m is not None and d.to_html() == m.to_html() and to_grid(d)[3]:
            lab.write_text(d.to_html().replace("<tr>", "\n<tr>").replace("</table>", "\n</table>") + "\n")
            n_same += 1
            continue
        n_diff += 1
        lines.append(f"## {sid}")
        if d is None or m is None:
            lines.append(f"- 파싱 실패: docling={d is not None}, 27b={m is not None}")
            continue
        gd, rd, cd, okd = grid_texts(d)
        gm, rm, cm, okm = grid_texts(m)
        lines.append(f"- docling {rd}×{cd} 격자{'O' if okd else 'X'} / 27b {rm}×{cm} 격자{'O' if okm else 'X'} / TEDS(27b vs docling) {teds(m, d):.3f}")
        diffs = [(k, gd.get(k), gm.get(k)) for k in sorted(set(gd) | set(gm)) if gd.get(k) != gm.get(k)]
        for k, a, b in diffs[:12]:
            lines.append(f"  - {k}: docling={a} | 27b={b}")
        if len(diffs) > 12:
            lines.append(f"  - … 외 {len(diffs) - 12}칸")
    (DEVX / "review.md").write_text(f"# 라벨 검토: 같음 {n_same}, 다름 {n_diff}\n\n" + "\n".join(lines) + "\n")
    print(f"같음(확정) {n_same}, 다름(검토 필요) {n_diff} → {DEVX/'review.md'}")


if __name__ == "__main__":
    main()
