"""1단계 동작 확인용 데이터 만들기 (ko-table-vlm 환경에서 실행).

    uv run --project ~/ttyon/study/ko-table-vlm python scripts/prep_sanity.py

dev 59표(라벨 없는 실제 문서, 평가 세트 아님)에 대해
  real.jsonl    : 2B 시스템 4개의 실제 출력 + 27B 출력과의 TEDS (품질의 대리 지표)
  corrupt.jsonl : 27B 출력(원본)과, 한 군데만 일부러 틀리게 만든 버전의 쌍
"""
import json
import random
import re
from pathlib import Path

from ko_table_vlm.metrics import teds
from ko_table_vlm.table import Cell, Table, extract_table_html, normalize_html, parse_table, to_grid

KTV = Path.home() / "ttyon/study/ko-table-vlm"
MANIFEST = KTV / "data/res/dev_all_1280/manifest.jsonl"
REF_RUN = "zs27b__dev"
SYSTEMS = ["final2b", "A0", "B_s0", "C_s1"]  # 반복 붕괴가 있는 것(final2b·A0)과 없는 것(B·C)을 섞어 품질 분포를 넓힌다
OUT = Path(__file__).resolve().parent.parent / "runs/sanity"


def load(run):
    return {p["id"]: p for p in map(json.loads, open(KTV / "runs" / run / "predictions.jsonl"))}


def table_of(pred):
    h = normalize_html(extract_table_html(pred.get("output") or "") or "")
    return parse_table(h) if h else None


def copy(t: Table) -> Table:
    return Table([[Cell(c.text, c.rowspan, c.colspan) for c in row] for row in t.rows])


# 단위로 쓰인 곳만 바꾼다: 복합 단위(억원 등)이거나 숫자 바로 뒤. ('지원'→'지불' 같은 단어 내부 치환 방지)
UNIT_SWAPS = [(re.compile(r"억원"), "억불"), (re.compile(r"백만원"), "백만불"), (re.compile(r"천원"), "천불"),
              (re.compile(r"조원"), "조불"), (re.compile(r"(?<=\d)원"), "불"), (re.compile(r"(?<=\d)%"), "%p"),
              (re.compile(r"(?<=\d)명"), "건"), (re.compile(r"(?<=\d)개소"), "개")]
DIGIT = re.compile(r"\d")


def corrupt(t: Table, kind: str, rng: random.Random) -> tuple[Table, str] | None:
    """한 군데만 바꾼 표와 설명. 적용할 곳이 없으면 None."""
    t = copy(t)
    cells = [(r, i, c) for r, row in enumerate(t.rows) for i, c in enumerate(row)]
    if kind == "digit":  # 숫자 한 자리 변경
        cand = [x for x in cells if DIGIT.search(x[2].text)]
        if not cand:
            return None
        _, _, c = rng.choice(cand)
        pos = [m.start() for m in DIGIT.finditer(c.text)]
        k = rng.choice(pos)
        new = str((int(c.text[k]) + rng.randint(1, 8)) % 10)
        before = c.text
        c.text = c.text[:k] + new + c.text[k + 1:]
        return t, f"{before} → {c.text}"
    if kind == "unit":  # 단위 어휘 치환 (블라인드 세트의 억불→억원과 같은 유형)
        for pat, b in UNIT_SWAPS:
            cand = [x for x in cells if pat.search(x[2].text)]
            if cand:
                _, _, c = rng.choice(cand)
                before = c.text
                c.text = pat.sub(b, c.text, count=1)
                return t, f"{before} → {c.text}"
        return None
    if kind == "row_drop":  # 행 하나 삭제 (세로 병합이 걸치지 않는 행만)
        covered = set()
        for r, row in enumerate(t.rows):
            for c in row:
                for k in range(1, c.rowspan):
                    covered.add(r + k)
        cand = [r for r, row in enumerate(t.rows)
                if r > 0 and r not in covered and all(c.rowspan == 1 for c in row) and len(t.rows) >= 3]
        if not cand:
            return None
        r = rng.choice(cand)
        txt = " | ".join(c.text for c in t.rows[r])[:60]
        del t.rows[r]
        return t, f"행 {r} 삭제: {txt}"
    if kind == "unmerge":  # 가로 병합 해제 (빈 칸을 채워 격자는 유지)
        cand = [x for x in cells if x[2].colspan > 1]
        if not cand:
            return None
        r, i, c = rng.choice(cand)
        k = c.colspan
        c.colspan = 1
        for _ in range(k - 1):
            t.rows[r].insert(i + 1, Cell("", c.rowspan, 1))
        return t, f"'{c.text[:20]}' colspan {k} → 1"
    raise ValueError(kind)


def main():
    rng = random.Random(0)
    OUT.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in open(MANIFEST)]
    ref = load(REF_RUN)
    systems = {s: load(f"{s}__dev") for s in SYSTEMS}
    n_ref = 0
    with open(OUT / "real.jsonl", "w") as fr, open(OUT / "corrupt.jsonl", "w") as fc:
        for m in man:
            p = ref.get(m["id"])
            if not p or p.get("finish_reason") != "stop":
                continue
            rt = table_of(p)
            if rt is None or not to_grid(rt)[3]:
                continue
            n_ref += 1
            image = str((MANIFEST.parent / m["image"]).resolve())
            for s, preds in systems.items():
                q = preds.get(m["id"])
                if not q:
                    continue
                qt = table_of(q)
                fr.write(json.dumps({
                    "id": m["id"], "image": image, "system": s,
                    "html": qt.to_html() if qt else None, "finish_reason": q.get("finish_reason"),
                    "grid_ok": bool(qt) and to_grid(qt)[3],
                    "teds_vs_27b": teds(qt, rt)}, ensure_ascii=False) + "\n")
            for kind in ["digit", "unit", "row_drop", "unmerge"]:
                c = corrupt(rt, kind, rng)
                if c:
                    fc.write(json.dumps({"id": m["id"], "image": image, "kind": kind, "change": c[1],
                                         "orig": rt.to_html(), "bad": c[0].to_html()}, ensure_ascii=False) + "\n")
    print(f"27B 기준 사용 가능 {n_ref}/{len(man)}표 → {OUT}")


if __name__ == "__main__":
    main()
