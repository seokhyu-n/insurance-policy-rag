"""리더보드 규칙(2-gram 포함률 >= 0.7) 자체 채점.

특약을 지정한 문항(item["rider"]가 있음)만 쪽 겹침 조건을 더한다. 특약 미지정 문항은 같은 조항이면
어느 쪽이든 정답이다(리더보드와 같음). strict=True면 모든 문항에 쪽 겹침을 적용한다(예전 규칙)."""
import re

_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TABLE_SEP = re.compile(r":?-{3,}:?")  # 마크다운 표 구분선(---, :---:)
_MD_CHARS = re.compile(r"[*#|>]")
_LEADING_DASH = re.compile(r"^[ \t]*- ", re.MULTILINE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """<br> 태그, 표 구분선(3개 이상 하이픈), 줄 맨 앞 '- ', 마크다운 기호(*#|>), 모든 공백을 제거한다."""
    text = _BR.sub("", text)
    text = _TABLE_SEP.sub("", text)
    text = _LEADING_DASH.sub("", text)
    text = _MD_CHARS.sub("", text)
    return _WS.sub("", text)


def _bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)}


def bigram_coverage(gold: str, passage: str) -> float:
    """gold 2-gram 집합 중 passage 2-gram 집합에 있는 비율.
    정규화 후 gold가 2자 미만(2-gram 없음)이면 0.0."""
    g = _bigrams(normalize(gold))
    if not g:
        return 0.0
    p = _bigrams(normalize(passage))
    return len(g & p) / len(g)


def is_correct(hit: dict, item: dict, threshold: float = 0.7, strict: bool = False) -> bool:
    if bigram_coverage(item["evidence_quote"], hit["text"]) < threshold:
        return False
    if not (strict or item.get("rider")):
        return True
    page = hit["page"]
    page_end = hit.get("page_end", page)
    if page_end is None:
        page_end = page
    return bool(set(range(page, page_end + 1)) & set(item["gold_pages"]))


def score(results: list, items: list, k: int = 5, strict: bool = False) -> dict:
    if len(results) != len(items):
        raise ValueError(f"results {len(results)}개와 items {len(items)}개의 길이가 다릅니다")
    ranks = []
    for hits, item in zip(results, items):
        rank = None
        for i, hit in enumerate(hits[:k], start=1):
            if is_correct(hit, item, strict=strict):
                rank = i
                break
        ranks.append(rank)
    n = len(items)
    div = n or 1
    return {
        "mrr@5": sum(1 / r for r in ranks if r) / div,
        "hit@1": sum(1 for r in ranks if r == 1) / div,
        "hit@5": sum(1 for r in ranks if r) / div,
        "n": n,
        "first_hit_rank": ranks,
    }
