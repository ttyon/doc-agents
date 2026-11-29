"""B2 질문 후보: 정답 표의 숫자 셀마다 (행 이름 경로, 열 헤더 경로, 값)과 페이지의 표 제목 후보를 보여준다.

    uv run python scripts/qa_candidates.py dev  > data/qa/candidates_dev.txt
질문 문장과 정답은 이 후보를 보고 사람이 쓴다 (data/qa/<split>.jsonl, 커밋하지 않음).
"""
import re
import sys

from ko_table_vlm.data import load_manifest
from ko_table_vlm.table import parse_table, to_grid

from doc_agents.extract.sets import SETS
from doc_agents.qa.tools import SPLITS, Corpus

NUM = re.compile(r"[△+-]?\d[\d,]*(\.\d+)?")
TITLE = re.compile(r"(추이|현황|동향|실적|수지|규모|비교|구성|결과|<|【|〈)")


def is_num(s: str) -> bool:
    return bool(s) and bool(re.fullmatch(r"[\s△+\-\d,.()\[\]%p위]+", s)) and bool(NUM.search(s))


def main(split: str):
    corpus = Corpus(split)
    for sn in SPLITS[split]:
        for r in load_manifest(SETS[sn]["manifest"]):
            t = parse_table(r["html"])
            cells, nr, nc, _ = to_grid(t)
            grid = {}
            for c in cells:
                for dr in range(c.rowspan):
                    for dc in range(c.colspan):
                        grid[(c.r + dr, c.c + dc)] = c
            body_start = next((i for i in range(nr) if sum(is_num(grid[(i, j)].text) for j in range(nc)) >= nc / 2), 1)
            page = corpus.peek(r["id"])["page_text"]
            titles = [x.strip() for x in re.split(r"(?<=[>】〉])|\s{2,}", page) if TITLE.search(x)][:4]
            print(f"\n## {r['id']}  ({nr}×{nc}, 헤더 {body_start}행)  제목 후보: {' / '.join(x[:40] for x in titles)}")
            for i in range(body_start, nr):
                rp = " > ".join(dict.fromkeys(grid[(i, j)].text for j in range(nc) if not is_num(grid[(i, j)].text) and grid[(i, j)].text))
                vals = []
                for j in range(nc):
                    c = grid[(i, j)]
                    if c.r == i and c.c == j and is_num(c.text):
                        cp = " > ".join(dict.fromkeys(grid[(h, j)].text for h in range(body_start) if grid[(h, j)].text))
                        vals.append(f"[{i},{j}] {cp}={c.text}")
                if vals:
                    print(f"  {rp[:30]:30s} | " + " ; ".join(vals))


if __name__ == "__main__":
    main(sys.argv[1])
