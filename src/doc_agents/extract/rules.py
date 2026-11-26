"""규칙 검사: 파싱 가능 / 격자 일관성 / 잘림 없음 / PDF 텍스트 대조.

PDF 대조는 ko-table-vlm 증류 필터(016)와 같은 방식: 셀을 공백으로 나눈 단어(정규화 후 2자 이상) 중
같은 PDF 페이지 텍스트(공백 제거, NFKC)에 들어 있는 비율.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from ko_table_vlm.table import clean_text, extract_table_html, normalize_html, parse_table, to_grid

ID_RE = re.compile(r"^(?P<doc>.+)_p(?P<page>\d{3})_t\d+$")
_SP = re.compile(r"\s+")


def norm(s: str) -> str:
    return _SP.sub("", unicodedata.normalize("NFKC", s))


@lru_cache(maxsize=256)
def page_text(pdf_dir: str, sample_id: str) -> str | None:
    """표 id(<문서>_p<쪽>_t<번호>)의 PDF 페이지 텍스트. PDF가 없으면 None."""
    m = ID_RE.match(sample_id)
    if not m:
        return None
    pdf = Path(pdf_dir) / f"{m['doc']}.pdf"
    if not pdf.exists():
        return None
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    i = int(m["page"]) - 1
    return norm(doc[i].get_textpage().get_text_range()) if 0 <= i < len(doc) else None


@dataclass
class RuleResult:
    parsed: bool
    grid_ok: bool
    complete: bool            # 잘리지 않음
    pdf_agree: float | None   # PDF가 없으면 None
    n_rows: int = 0
    n_cols: int = 0

    def passes(self, rho: float) -> bool:
        ok = self.parsed and self.grid_ok and self.complete
        if self.pdf_agree is not None:
            ok = ok and self.pdf_agree >= rho
        return ok

    def to_dict(self) -> dict:
        return asdict(self)


def table_html(output: str | None) -> str | None:
    """모델 원문 출력 → 정규화된 표 HTML (파싱 불가면 None)."""
    h = normalize_html(extract_table_html(output or "") or "")
    t = parse_table(h) if h else None
    return t.to_html() if t else None


def check(output: str | None, finish_reason: str | None, pdf_dir: str | None, sample_id: str) -> RuleResult:
    h = table_html(output)
    if h is None:
        return RuleResult(False, False, finish_reason == "stop", None)
    t = parse_table(h)
    cells, nr, nc, ok = to_grid(t)
    agree = None
    text = page_text(str(pdf_dir), sample_id) if pdf_dir else None
    if text is not None:
        words = [norm(w) for c in cells for w in clean_text(c.text).split(" ") if len(norm(w)) >= 2]
        agree = sum(w in text for w in words) / len(words) if words else 0.0
    return RuleResult(True, ok, finish_reason == "stop", agree, nr, nc)
