"""월별 추이표(행마다 '값 (증감)' 셀) 정답을 PDF 원문 숫자열로 만든다.

    uv run python scripts/series_label.py <id> spec.json
spec = {"header": ["구분", "'25.5", ...], "rows": [["이름", "값1 값2 ...", "(증감1) (증감2) ..."], ...]}
증감 줄이 빈 문자열이면 값만 넣는다.
"""
import json
import sys
from pathlib import Path

from ko_table_vlm.table import Cell, Table

sys.path.insert(0, str(Path(__file__).parent))
from save_label import save  # noqa: E402


def build(spec: dict) -> Table:
    """spec["sub_from"] = k 이면 k번째 데이터 행부터 하위 항목: 왼쪽에 세로 병합 빈 칸 + 이름 (들여쓴 칸이 선으로 그려진 표).
    그때 헤더 첫 칸과 상위 항목 이름은 colspan 2."""
    n = len(spec["header"]) - 1
    k = spec.get("sub_from")
    nested = k is not None
    head = [Cell(spec["header"][0], colspan=2 if nested else 1)] + [Cell(h) for h in spec["header"][1:]]
    rows = [head]
    for i, (name, vals, chgs) in enumerate(spec["rows"]):
        v = vals.split()
        c = chgs.split() if chgs else [""] * n
        assert len(v) == n and len(c) == n, f"{name}: 값 {len(v)}, 증감 {len(c)}, 열 {n}"
        data = [Cell(f"{a} {b}".strip()) for a, b in zip(v, c)]
        if not nested:
            first = [Cell(name)]
        elif i < k:
            first = [Cell(name, colspan=2)]
        elif i == k:
            first = [Cell("", rowspan=len(spec["rows"]) - k), Cell(name)]
        else:
            first = [Cell(name)]
        rows.append(first + data)
    return Table(rows)


if __name__ == "__main__":
    sid, spec_path = sys.argv[1], sys.argv[2]
    save(sid, build(json.loads(Path(spec_path).read_text())))
