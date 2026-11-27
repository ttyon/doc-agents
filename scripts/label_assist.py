"""devx 라벨 검수 도우미: 27B 초안을 행 단위로 보여주고, PDF 원문에 없는 단어가 있는 셀에 ⚠ 표시.

    uv run python scripts/label_assist.py <id> [<id> ...]
    → 화면 출력 + data/devx/review/<id>.txt

검수 후 정답은 data/devx/labels/<id>.html 에 (DRAFT 표시 없이) 저장한다.
"""
import json
import sys
from pathlib import Path

from ko_table_vlm.table import clean_text, extract_table_html, normalize_html, parse_table, to_grid

from doc_agents.extract.rules import norm, page_text

ROOT = Path(__file__).resolve().parent.parent
DEVX = ROOT / "data/devx"
preds = {p["id"]: p for p in map(json.loads, open(ROOT / "runs/draft27b__devx/predictions.jsonl"))}


def show(sid: str) -> str:
    text = page_text(str(DEVX / "pdfs"), sid) or ""
    p = preds[sid]
    t = parse_table(normalize_html(extract_table_html(p["output"]) or "") or "")
    lines = [f"# {sid}  (27B finish={p.get('finish_reason')})"]
    if t is None:
        return "\n".join(lines + ["27B 파싱 불가"])
    cells, nr, nc, ok = to_grid(t)
    lines.append(f"{nr}×{nc} 격자{'O' if ok else 'X'}")
    for r, row in enumerate(t.rows):
        out = []
        for c in row:
            words = [w for w in clean_text(c.text).split(" ") if len(norm(w)) >= 1]
            bad = [w for w in words if norm(w) not in text]
            span = (f"r{c.rowspan}" if c.rowspan > 1 else "") + (f"c{c.colspan}" if c.colspan > 1 else "")
            out.append(("⚠" if bad else "") + (f"[{span}]" if span else "") + clean_text(c.text))
        lines.append(f"{r:2d}| " + " | ".join(out))
    return "\n".join(lines)


if __name__ == "__main__":
    (DEVX / "review").mkdir(exist_ok=True)
    for sid in sys.argv[1:]:
        s = show(sid)
        (DEVX / "review" / f"{sid}.txt").write_text(s + "\n")
        print(s, "\n")
