"""2단계 청킹: 방법 이름 → 함수. 결과는 [{"chunk_id", "text", "page", "page_end"}]"""

from __future__ import annotations

import bisect


def _recursive(pages: list[dict], size: int, overlap: int) -> list[dict]:
    return _split(pages, size, overlap, separators=None)


# 조항 단위: 제목(#) → 조(제n조) → 항(①~⑳) → 호(1.) → 문단 → 줄 → 공백 순으로 큰 경계부터 자르고,
# 작은 조각은 size까지 이어 붙인다 (RecursiveCharacterTextSplitter의 동작). 경계 표시는 다음 조각의 앞에 남긴다.
CLAUSE_SEPARATORS = [
    r"\n(?=\s*(?:- )?#{1,6} )",
    r"\n(?=\s*(?:- )?(?:#{1,6} )?제\d+조)",
    r"\n(?=\s*(?:- )?[①-⑳])",
    r"\n(?=\s*(?:- )?\d+\. )",
    r"\n\n",
    r"\n",
    r" ",
    r"",
]


MIN_LEN = 150  # 대회 채점에서 150자 미만 passage는 불리하다


def _clause(pages: list[dict], size: int, overlap: int) -> list[dict]:
    """조항 경계로 자른 뒤, 150자 미만 조각은 합쳐도 size를 넘지 않으면 다음 조각(없으면 이전 조각)과 합친다.
    합칠 때 겹침이 중복되지 않도록 overlap은 0을 권장한다."""
    rows = _split(pages, size, overlap, separators=CLAUSE_SEPARATORS)
    merged: list[dict] = []
    i = 0
    while i < len(rows):
        cur = dict(rows[i])
        while len(cur["text"]) < MIN_LEN and i + 1 < len(rows) and len(cur["text"]) + 2 + len(rows[i + 1]["text"]) <= size:
            i += 1
            cur = {**cur, "text": cur["text"] + "\n\n" + rows[i]["text"], "page_end": rows[i]["page_end"]}
        if len(cur["text"]) < MIN_LEN and merged and len(merged[-1]["text"]) + 2 + len(cur["text"]) <= size:
            prev = merged[-1]
            merged[-1] = {**prev, "text": prev["text"] + "\n\n" + cur["text"], "page_end": cur["page_end"]}
        else:
            merged.append(cur)
        i += 1
    return [{**c, "chunk_id": f"c{n:05d}"} for n, c in enumerate(merged)]


def _split(pages: list[dict], size: int, overlap: int, separators: list[str] | None) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    sep = "\n\n"
    starts, parts, pos = [], [], 0
    for p in pages:
        starts.append(pos)
        parts.append(p["text"])
        pos += len(p["text"]) + len(sep)
    text = sep.join(parts)
    page_at = lambda i: pages[bisect.bisect_right(starts, i) - 1]["page"]

    if separators is None:  # run01의 기본 동작 그대로 (baseline.chunk와 같은 결과)
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    else:
        splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True,
                                                  separators=separators, is_separator_regex=True, keep_separator="start")
    rows = []
    for d in splitter.create_documents([text]):
        s = d.metadata["start_index"]
        rows.append({"chunk_id": f"c{len(rows):05d}", "text": d.page_content,
                     "page": page_at(s), "page_end": page_at(s + len(d.page_content) - 1)})
    return rows


CHUNKERS = {"recursive": _recursive, "clause": _clause}


def chunk(pages: list[dict], method: str, size: int, overlap: int) -> list[dict]:
    if method not in CHUNKERS:
        raise ValueError(f"알 수 없는 청커 {method!r} (가능: {sorted(CHUNKERS)})")
    return CHUNKERS[method](pages, size, overlap)
