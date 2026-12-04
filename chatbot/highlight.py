"""근거 하이라이트 (선택 기법 3): 근거 원문에서 답변이 인용한 문장(quote)과 겹치는 곳을 찾아 화면에서 강조한다.

LLM을 부르지 않고 코드로만 찾는다.
1) 그대로 찾기: 공백·줄바꿈·마크다운 기호(*#|>)를 빼고 비교해, 인용이 원문에 그대로 있으면 그 자리만 강조
   인용을 '…'로 줄여 쓴 경우는 조각마다 따로 찾는다
   전체가 없으면 표 칸·괄호 단위 조각을 그대로 찾아 조각만 강조(인용 글자의 절반 이상 찾았을 때)
2) 문장 단위로 찾기: 그대로 없으면(모델이 기호를 빼거나 띄어쓰기를 바꿔 옮긴 경우) 원문을 문장으로 나눠
   글자 2개 묶음(2-gram)이 많이 겹치는 문장을 통째로 강조. 대회 채점 방식(2-gram 겹침)과 같은 생각
반환은 원문 글자 위치 [시작, 끝) 목록(겹치면 합침). 화면은 그 위치에 <mark>를 씌운다.
"""

from __future__ import annotations

import re

_SKIP = re.compile(r"\s|[*#|>]")
_BR = re.compile(r"<br\s*/?>", re.I)
_ELLIPSIS = re.compile(r"\.{2,}|…")  # 모델이 인용을 줄여 쓴 자리("A ... B")
_PIECE_SPLIT = re.compile(r"[|,()「」『』\"'·:;<>]")  # 표 칸·괄호·따옴표에서 나눠 조각마다 찾기
_SENT_END = re.compile(r"[.!?。](?=\s|$)|\n")
MIN_QUOTE = 4          # 기호·공백을 뺀 인용이 이보다 짧으면 강조하지 않음
SENT_COVER = 0.6       # 문장의 2-gram 중 인용에 있는 비율이 이 이상이면 그 문장을 강조
QUOTE_COVER = 0.8      # 또는 인용의 2-gram 중 그 문장에 있는 비율이 이 이상(인용이 문장 일부를 바꿔 쓴 경우)
PIECE_MIN = 6          # 조각 찾기: 이보다 짧은 조각은 우연히 맞을 수 있어 쓰지 않음
MIN_SHARED = 4         # 우연히 겹치는 것을 막는 최소 공통 2-gram 수


def _compact(text: str) -> tuple[str, list[int]]:
    """공백·기호를 뺀 글자와, 그 글자들의 원문 위치."""
    chars, pos = [], []
    tag = set()  # 표 칸 안 줄바꿈 <br> 태그 글자는 건너뛴다(대회 채점의 normalize와 같음)
    for m in _BR.finditer(text):
        tag.update(range(m.start(), m.end()))
    for i, ch in enumerate(text):
        if i not in tag and not _SKIP.match(ch):
            chars.append(ch)
            pos.append(i)
    return "".join(chars), pos


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _sentences(text: str) -> list[tuple[int, int]]:
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        end = m.end() if m.group() != "\n" else m.start()
        out.append((start, end))
        start = m.end()
    out.append((start, len(text)))
    spans = []
    for a, b in out:  # 앞뒤 공백 빼기
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def _exact(text: str, comp: str, pos: list[int], q: str) -> list[tuple[int, int]]:
    spans, i = [], comp.find(q)
    while i >= 0:
        spans.append((pos[i], pos[i + len(q) - 1] + 1))
        i = comp.find(q, i + 1)
    return spans


def _by_pieces(text: str, comp: str, pos: list[int], part: str, q_len: int) -> list[tuple[int, int]]:
    """인용 전체는 없지만 표 칸·괄호 단위 조각들은 그대로 있는 경우(모델이 표를 한 줄로 옮김 등).
    찾은 조각 글자가 인용의 절반 이상이면 그 조각들만 강조한다(문장 통째보다 좁게)."""
    spans, got = [], 0
    for piece in _PIECE_SPLIT.split(part):
        pc = _compact(piece)[0]
        if len(pc) < PIECE_MIN:
            continue
        found = _exact(text, comp, pos, pc)[:1]
        if found:
            spans += found
            got += len(pc)
    return spans if got >= q_len / 2 else []


def _by_sentence(text: str, q: str) -> list[tuple[int, int]]:
    qb = _bigrams(q)
    spans = []
    for a, b in _sentences(text):
        sb = _bigrams(_compact(text[a:b])[0])
        if not sb:
            continue
        shared = len(sb & qb)
        if shared >= MIN_SHARED and (shared / len(sb) >= SENT_COVER or shared / len(qb) >= QUOTE_COVER):
            spans.append((a, b))
    return spans


def _merge(spans: list[tuple[int, int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def highlight_spans(text: str, quotes: list[str]) -> list[list[int]]:
    comp, pos = _compact(text)
    spans: list[tuple[int, int]] = []
    parts = [p for quote in quotes for p in _ELLIPSIS.split(quote or "")]
    for part in parts:
        q = _compact(part)[0]
        if len(q) < MIN_QUOTE:
            continue
        found = _exact(text, comp, pos, q) or _by_pieces(text, comp, pos, part, len(q))
        spans += found or _by_sentence(text, q)
    return _merge(spans)


def attach(hits: list[dict], citations: list[dict]) -> list[dict]:
    """각 근거에 그 근거를 인용한 quote들의 강조 위치를 붙인다. 인용하지 않은 근거는 빈 목록."""
    by_chunk: dict[str, list[str]] = {}
    for c in citations:
        by_chunk.setdefault(c.get("chunk_id"), []).append(c.get("quote", ""))
    return [{**h, "highlights": highlight_spans(h.get("text", ""), by_chunk.get(h.get("chunk_id"), []))} for h in hits]
