"""특약 정보: PDF 목차로 쪽 → 특약명을 정하고, 질문에서 특약 이름을 찾는다.

대회 규칙상 질문이 특약을 지정하면 그 특약의 조항만 정답이다. 보통약관과 여러 특약에 거의 같은 조항이
반복되므로, 검색이 "어느 특약 문단인지" 알 수 있게 하는 데 쓴다 (run04: 특약 필터, 특약 머리말).

별칭 규칙은 PDF 목차의 특약 이름만 보고 만든 일반 규칙이다. 대회 질문을 보며 다듬지 않았다.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 질문에 나오는 별칭 -> 특약명 앞부분 (정확한 이름은 rider_map 결과에서 찾는다)
ALIASES = {
    "보철": "보철치료보장특약",
    "크라운": "크라운치료보장특약",
    "임플란트": "특정임플란트치조골이식술치료보장특약",
    "치조골": "특정임플란트치조골이식술치료보장특약",
    "대리청구": "보험금 대리청구 지정서비스특약",
    "장애인전용": "장애인전용보험전환특약",
    "제한부": "특정신체부위·질병보장제한부 인수특약",
    "하체인수": "표준하체인수특약",
    "단체취급": "신한단체취급보험료할인특약",
    "단체": "신한단체취급보험료할인특약",
}


def rider_map(pdf_path) -> dict[int, str | None]:
    """PDF 목차(2단계)에서 '...특약...' 항목의 쪽 범위를 구해 쪽→특약명 사전을 만든다. 보통약관 쪽은 None."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    toc = [(t, p) for lvl, t, p in doc.get_toc() if lvl == 2]
    result: dict[int, str | None] = {p: None for p in range(1, doc.page_count + 1)}
    for i, (title, start) in enumerate(toc):
        if "특약" not in title:
            continue
        end = toc[i + 1][1] - 1 if i + 1 < len(toc) else doc.page_count
        name = re.sub(r"\(무배당[^)]*\)\s*$", "", title).strip()
        for p in range(start, end + 1):
            result[p] = name
    return result


def rider_candidates(question: str, rider_names: list[str]) -> list[str]:
    """질문에 별칭이 나오는 특약 이름들 (여러 개일 수 있다)."""
    found = set()
    for alias, prefix in ALIASES.items():
        if alias in question:
            found |= {n for n in rider_names if n.startswith(prefix)}
    return sorted(found)


def detect_rider(question: str, rider_names: list[str]) -> str | None:
    """질문이 특약 하나를 지정하면 그 이름, 아니면 None.
    '특약'이라는 말과 별칭이 함께 있고, 가리키는 특약이 정확히 하나일 때만 지정으로 본다."""
    if "특약" not in question:
        return None
    cands = rider_candidates(question, rider_names)
    return cands[0] if len(cands) == 1 else None


def tag_chunks(chunks: list[dict], rmap: dict[int, str | None], header: bool = False) -> list[dict]:
    """청크마다 시작 쪽의 특약명(rider)을 붙인다. header=True면 검색에만 쓰는 search_text 앞에
    '[특약명]'을 붙인다. 제출하는 text는 원문 그대로 둔다 (500자 제한과 채점에 영향 없음)."""
    out = []
    for c in chunks:
        rider = rmap.get(c["page"])
        t = {**c, "rider": rider}
        if header and rider:
            t["search_text"] = f"[{rider}] {c['text']}"
        out.append(t)
    return out
