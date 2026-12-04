"""제출 문단 채우기 (run18): 순위(어떤 청크를 몇 위에 내는지)는 그대로 두고, 제출하는 글만 알차게 만든다.

대회 채점은 "passage 하나가 정답 근거 글자(2-gram)의 70% 이상을 담으면 정답"이고 passage는 500자까지다.
pymupdf4llm 청크에는 마크다운 기호(#, *, |, 표 구분선), HTML 태그(<br>, <u>), 겹친 공백이 섞여 500자를 차지하고,
`<u>보험금</u>을`처럼 낱말 사이에 낀 태그는 2-gram을 끊는다. 그래서
1) 청크 원문에서 기호·태그를 빼고 공백을 하나로 줄이고(clean),
2) 남는 자리를 약관 원문의 바로 앞·뒤 글로 채운다(fill).
원래 청크의 글은 모두 그대로 들어가므로, 원래 정답이던 passage는 그대로 정답이다(평가셋 확인: 잃는 것 0).
순위가 바뀌지 않아 LLM을 다시 부르지 않는다: 커밋된 runs/<run>/retrieval.json만으로 제출 파일을 만든다.

  venv\\Scripts\\python.exe -m rag.passage configs/run17a.json runs/run17a/retrieval.json runs/run18b --back 0.5
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_CMT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"</?(?:u|sup|sub|mark|b|i|span)[^>]*>", re.I)
_BR = re.compile(r"<br\s*/?>", re.I)
_SEP = re.compile(r":?-{3,}:?")  # 마크다운 표 구분선
_MD = re.compile(r"[*#|>]")
_LEAD = re.compile(r"^[ \t]*- ", re.M)  # 줄 맨 앞 목록 표시
_WS = re.compile(r"\s+")
# run18c: 쪽마다 반복되는 머리글·꼬리글 줄(쪽 번호, "SHINHAN LIFE 160", 상품명·특약명 + 쪽 번호). 줄 전체가 이 모양일 때만 뺀다
_HEADER = re.compile(
    r"^[ \t]*(?:\d{1,3}|-\s*\d{1,3}\s*-|SHINHAN LIFE\s*\d{1,3}"
    r"|ThePride신한우리아이치아보험PlusⅢ\(무배당, 갱신형\)\s*\d{1,3}"
    r"|[^\n]{0,60}특약[^\n]{0,20}\(무배당, 갱신형\)\s+\d{1,3}|[^\n]{0,40}인수특약\s+\d{1,3})[ \t]*$", re.M)


def clean(text: str, drop_headers: bool = False) -> str:
    """마크다운 기호·HTML 태그·주석을 빼고 공백을 하나로 줄인다. 글자(내용)는 그대로다.
    drop_headers=True(run18c)면 쪽 머리글·꼬리글 줄도 뺀다(쪽이 바뀌는 곳에서 끊긴 문장이 이어진다)."""
    t = _HEADER.sub("", text) if drop_headers else text
    t = _CMT.sub(" ", t)
    t = _TAG.sub("", t)  # 밑줄 등은 낱말 사이에 끼므로 공백 없이 뺀다
    t = _BR.sub(" ", t)
    t = _SEP.sub(" ", t)
    t = _LEAD.sub("", t)
    t = _MD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def document(config: dict) -> tuple[str, dict[str, tuple[int, int]]]:
    """청킹에 쓴 원문 전체(쪽을 \\n\\n으로 이음)와 chunk_id → (시작 위치, 길이). rag.chunk._split과 같은 방법."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from rag.parse import parse

    c = config["chunker"]
    pages = parse(config["parser"])
    text = "\n\n".join(p["text"] for p in pages)
    if c["method"] == "recursive":
        splitter = RecursiveCharacterTextSplitter(chunk_size=c["size"], chunk_overlap=c["overlap"], add_start_index=True)
        docs = splitter.create_documents([text])
        return text, {f"c{i:05d}": (d.metadata["start_index"], len(d.page_content)) for i, d in enumerate(docs)}
    # 다른 청킹(run25: 조항 단위 등)은 청크 글의 앞·끝 조각을 원문에서 차례로 찾아 위치를 잡는다
    from rag.chunk import chunk

    return text, locate(text, chunk(pages, c["method"], c["size"], c["overlap"]))


def locate(text: str, chunks: list[dict], probe: int = 40) -> dict[str, tuple[int, int]]:
    """청크마다 (원문 시작 위치, 원문에서 차지하는 길이). 청크가 원문 순서대로 나온다고 보고 앞에서부터 찾는다.
    조항 청킹은 짧은 조각을 '\\n\\n'으로 이어 붙여 청크 글이 원문과 글자 단위로 같지 않을 수 있어, 앞·끝 probe자만 찾는다."""
    # 공백(줄바꿈 포함)은 청킹 과정에서 바뀔 수 있어, 공백을 뺀 글끼리 비교하고 원래 위치로 되돌린다
    keep = [i for i, ch in enumerate(text) if not ch.isspace()]
    flat = "".join(text[i] for i in keep)
    out, cur = {}, 0
    for ch in chunks:
        t = _WS.sub("", ch["text"])
        head, tail = t[:probe], t[-probe:]
        s = flat.find(head, cur)
        if s < 0:
            raise ValueError(f"{ch['chunk_id']}: 청크 앞부분을 원문에서 찾지 못했습니다")
        e = flat.find(tail, s + max(0, len(t) - len(tail)))  # 끝 조각은 청크 길이만큼 뒤에 있다
        if e < 0:
            raise ValueError(f"{ch['chunk_id']}: 청크 끝부분을 원문에서 찾지 못했습니다")
        a, b = keep[s], keep[e + len(tail) - 1] + 1
        out[ch["chunk_id"]] = (a, b - a)
        cur = s + 1  # 겹침이 있으면 다음 청크가 이 청크 안에서 시작할 수 있다
    return out


def _grow(text: str, start: int, end: int, want: int, forward: bool, drop_headers: bool = False) -> str:
    """원문을 50자씩 늘려 가며 clean한 길이가 want 이상이 될 때까지 앞(또는 뒤) 글을 가져온다."""
    out, k = "", 50
    while len(out) < want:
        a, b = (end, end + k) if forward else (max(0, start - k), start)
        out = clean(text[a:b], drop_headers)
        if (forward and b >= len(text)) or (not forward and a == 0):
            break
        k += 50
    return out


_ITEM = re.compile(r"(?:\d{1,2}\.|[가-하]\.)\s")  # 하위 항목 번호로 시작 ("1. …", "가. …")
LEAD_MAX = 200  # 붙일 앞 문장 최대 길이
_SENT_END = re.compile(r"다\.\s")


def _lead_sentence(text: str, start: int, want: int, drop_headers: bool = False) -> str:
    """청크 바로 앞의 마지막 문장(앞 글의 마지막 '다.' 문장). 길면 want자 안으로 앞을 자르고 잘린 낱말은 버린다."""
    back = clean(text[max(0, start - 600):start], drop_headers)
    ends = [m.end() for m in _SENT_END.finditer(back + " ") if m.end() < len(back)]  # 맨 끝의 '다.'는 그 문장의 끝
    lead = back[ends[-1]:] if ends else back
    if len(lead) > want:
        lead = lead[-want:]
        lead = lead[lead.index(" ") + 1:] if " " in lead else ""
    return lead.strip()


def fill(text: str, starts: dict[str, tuple[int, int]], chunk_id: str, limit: int = 500, back: float = 0.0,
         drop_headers: bool = False, lead_items: bool = False) -> str:
    """청크 글(clean) + 남는 자리를 원문 앞(back 비율)·뒤로 채운 passage. 원래 청크 글은 자르지 않는다.
    lead_items=True(run21)면 "1." "가." 같은 하위 항목으로 시작하는 청크에만 바로 앞 문장(보통 "다음 각 호…")을 붙인다."""
    s, n = starts[chunk_id]
    core = clean(text[s:s + n], drop_headers)[:limit]
    room = limit - len(core)
    before_n = int(room * back)
    before = ""
    if lead_items and _ITEM.match(core) and room > 1:
        before = _lead_sentence(text, s, min(room - 1, LEAD_MAX), drop_headers)
    elif before_n > 1:
        before = _grow(text, s, s, before_n, forward=False, drop_headers=drop_headers)[-(before_n - 1):]
        if " " in before:
            before = before[before.index(" ") + 1:]  # 잘린 앞 낱말은 버린다
    out = f"{before} {core}" if before else core
    rest = limit - len(out) - 1
    if rest > 0:
        after = _grow(text, s, s + n, rest, forward=True, drop_headers=drop_headers)
        if len(after) > rest:
            after = after[:rest]
            if " " in after:
                after = after[:after.rindex(" ")]  # 잘린 뒤 낱말은 버린다
        if after:
            out = f"{out} {after}"
    return out[:limit]


GUIDE_BACKS = (0.0, 0.5, 1.0)  # 뒤로만 / 반반 / 앞으로만


def guided_fill(text: str, starts: dict[str, tuple[int, int]], chunk_id: str, reference: str, limit: int = 500) -> str:
    """run23: 남는 자리를 앞·뒤 중 어디로 채울지 질문 쪽 글(reference: 질문 + 바꾼 검색어 + HyDE 가상 답변)로 고른다.
    후보(GUIDE_BACKS)마다 '원래 청크에 없는, 새로 붙인 글'의 2-gram이 reference와 몇 개 겹치는지 세어 가장 많은 것을 쓴다.
    동점이면 뒤로만(run18a·run20p와 같음). 원래 청크 글은 어느 후보든 그대로 들어간다.
    정답을 보지 않고 질문에서 나온 글만 쓰므로 대회 규칙(정답을 사람이 찾지 않음)에 맞다."""
    from rag.evaluate import _bigrams, normalize

    s, n = starts[chunk_id]
    ref = _bigrams(normalize(reference))
    core = _bigrams(normalize(clean(text[s:s + n])))
    best = None
    for b in GUIDE_BACKS:
        out = fill(text, starts, chunk_id, limit=limit, back=b)
        score = len((_bigrams(normalize(out)) - core) & ref)
        if best is None or score > best[0]:  # 같으면 앞 후보(뒤로만)가 남는다
            best = (score, out)
    return best[1]


def guide_texts(questions: list[str]) -> dict[str, str]:
    """질문 → 질문 + 바꾼 검색어 + HyDE 가상 답변 (커밋된 저장 파일만 읽는다. API 호출 없음)."""
    root = Path(__file__).resolve().parent.parent / "data" / "rewrites"
    rw = json.loads((root / "claude-haiku-5-5.json").read_text(encoding="utf-8"))["queries"]
    hy = json.loads((root / "hyde-claude-haiku-5-5.json").read_text(encoding="utf-8"))["passages"]
    return {q: " ".join([q, rw.get(q, ""), hy.get(q, "")]) for q in questions}


def rebuild(config: dict, retrieval: list[dict], template: list[dict], back: float = 0.0,
            drop_headers: bool = False, lead_items: bool = False, guided: bool = False) -> dict:
    """retrieval.json(문항마다 chunk_id 순위)으로 채운 passage의 제출 파일을 만든다."""
    text, starts = document(config)
    by_id = {r["id"]: r["hits"] for r in retrieval}
    refs = guide_texts([it["question"] for it in template]) if guided else {}

    def one(q: str, cid: str) -> str:
        if guided:
            return guided_fill(text, starts, cid, refs[q])
        return fill(text, starts, cid, back=back, drop_headers=drop_headers, lead_items=lead_items)

    return {"results": [{"id": it["id"], "question": it["question"],
                         "contexts": [one(it["question"], h["chunk_id"]) for h in by_id[it["id"]]]}
                        for it in template]}


def main(argv: list[str] | None = None) -> int:
    import argparse

    import baseline

    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="순위를 만든 Run의 설정 (청킹 정보)")
    ap.add_argument("retrieval", help="그 Run의 retrieval.json")
    ap.add_argument("out_dir")
    ap.add_argument("--back", type=float, default=0.0, help="남는 자리 중 앞 글로 채울 비율 (0: 뒤로만)")
    ap.add_argument("--drop-headers", action="store_true", help="쪽 머리글·꼬리글 줄을 뺀다 (run18c)")
    ap.add_argument("--lead-items", action="store_true", help="하위 항목으로 시작하는 문단에 앞 문장을 붙인다 (run21)")
    ap.add_argument("--guided", action="store_true",
                    help="앞·뒤 중 질문(바꾼 검색어·HyDE 포함)과 더 겹치는 쪽으로 채운다 (run23, --back 등과 같이 쓰지 않음)")
    args = ap.parse_args(argv)
    if args.guided and (args.back or args.drop_headers or args.lead_items):
        ap.error("--guided는 --back, --drop-headers, --lead-items와 같이 쓸 수 없습니다")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    retrieval = json.loads(Path(args.retrieval).read_text(encoding="utf-8"))
    template = json.loads(baseline.TEMPLATE.read_text(encoding="utf-8"))["results"]
    sub = rebuild(config, retrieval, template, back=args.back, drop_headers=args.drop_headers,
                  lead_items=args.lead_items, guided=args.guided)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "submission.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2), encoding="utf-8")
    checks = baseline.validate(out / "submission.json", baseline.TEMPLATE)
    baseline.print_checks(checks)
    return 0 if baseline.passed(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
