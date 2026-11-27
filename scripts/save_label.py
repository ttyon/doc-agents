"""검수한 정답 저장: 초안(27B 또는 Docling)에 셀 수정만 적용하거나, 전체 HTML을 직접 준다.

    uv run python scripts/save_label.py <id> --base 27b --set '0,0=구분' --set '1,0=K-푸드+(총계, A+B)'
    uv run python scripts/save_label.py <id> --html-file fixed.html
(r,i) = r번째 <tr>의 i번째 <td> (격자 좌표가 아니라 HTML 순서). 저장 전에 격자 일관성을 검사한다.
"""
import argparse
import json
from pathlib import Path

from ko_table_vlm.table import extract_table_html, normalize_html, parse_table, to_grid

ROOT = Path(__file__).resolve().parent.parent
DEVX = ROOT / "data/devx"


def base_table(sid: str, base: str):
    if base == "27b":
        preds = {p["id"]: p for p in map(json.loads, open(ROOT / "runs/draft27b__devx/predictions.jsonl"))}
        return parse_table(normalize_html(extract_table_html(preds[sid]["output"]) or "") or "")
    return parse_table(normalize_html((DEVX / "labels" / f"{sid}.html").read_text()) or "")


def save(sid: str, t) -> None:
    cells, nr, nc, ok = to_grid(t)
    assert ok, f"{sid}: 격자 불일치 {nr}×{nc}"
    (DEVX / "labels" / f"{sid}.html").write_text(t.to_html().replace("<tr>", "\n<tr>").replace("</table>", "\n</table>") + "\n")
    print(f"저장 {sid}: {nr}×{nc}, 병합 {sum(c.rowspan > 1 or c.colspan > 1 for c in cells)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--base", choices=["27b", "docling"], default="27b")
    ap.add_argument("--set", action="append", default=[], help="r,i=텍스트")
    ap.add_argument("--html-file")
    a = ap.parse_args()
    if a.html_file:
        t = parse_table(normalize_html(Path(a.html_file).read_text()) or "")
    else:
        t = base_table(a.id, a.base)
        for s in a.set:
            pos, text = s.split("=", 1)
            r, i = map(int, pos.split(","))
            t.rows[r][i].text = text
    save(a.id, t)


if __name__ == "__main__":
    main()
