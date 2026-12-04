"""검색 코퍼스: 대회 검색 시스템(rag/)을 챗봇 도구가 쓰기 좋게 감싼다.

- 청크는 서버 시작 때 한 번 만든다(Corpus.load). 검색은 rag.retrieve.search를 그대로 부른다(코드 수정 없음).
- 검색 설정은 chatbot/config.json의 파일 경로(base_config, escalate_config)로 고른다. escalate_config가 null이면 비상 재검색을 하지 않는다.
  대회 쪽에서 더 좋은 run이 나오면 그 경로만 바꾼다.
- 청크에는 쪽·특약명만 있어서, 인용에 쓸 조항 이름(제N조(...))을 쪽 텍스트에서 찾아 붙인다.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from rag.retrieve import search as rag_search

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
CONTRACTS_PATH = Path(__file__).resolve().parent / "data" / "contracts.json"

# 줄 머리에서 시작해 그 줄 끝에서 끝나는 짧은 조항 제목만 센다. 실제 약관은 "###### 제3조  보험금의 지급사유"처럼
# 괄호가 없고, 본문 속 "제3조(...)에서 정한" 같은 참조나 "제5조에 따라 …"로 시작하는 긴 본문 줄은 제외한다.
HEADING = re.compile(
    r"(?m)^[ \t#>*\-]*(제\d+조(?:의\d+)?)[ \t]*(?:\(([^)\n]{1,40})\)|[ \t]([^\n]{1,40}?))[ \t]*$")
HEAD_WINDOW = 100  # 청크 첫 부분(이 글자 수 안)에 제목이 있으면 그 조항으로 본다
MIN_OVERLAP = 5  # get_clause에서 이웃 청크의 겹친 글로 보는 최소 길이


def load_config(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


def _read_run_config(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def check_same_chunks(base: dict, esc: dict) -> None:
    """두 검색 설정이 같은 청크를 쓰는지 확인한다(청크는 한 번만 만들기 때문)."""
    if base.get("parser") != esc.get("parser") or base.get("chunker") != esc.get("chunker"):
        raise ValueError(f"base({base.get('run_id')})와 escalate({esc.get('run_id')})의 파서·청킹 설정이 다릅니다")


def _title(m: re.Match) -> str:
    """'제3조' + '보험금의 지급사유' → '제3조(보험금의 지급사유)' (공백은 하나로)."""
    name = re.sub(r"\s+", " ", (m.group(2) or m.group(3)).strip())
    return f"{m.group(1)}({name})"


def _merge(a: str, b: str) -> str:
    """b의 앞부분이 a의 끝과 겹치면(청킹 겹침) 한 번만 남기고 잇는다."""
    for n in range(min(len(a), len(b), 400), MIN_OVERLAP - 1, -1):
        if a.endswith(b[:n]):
            return a + b[n:]
    return a + "\n" + b


class Corpus:
    def __init__(self, base_config: dict, escalate_config: dict | None, pages: list[dict], chunks: list[dict]):
        self.base_config = base_config
        self.escalate_config = escalate_config  # None이면 비상 재검색을 하지 않는다(v3)
        self.can_escalate = escalate_config is not None
        self.chunks = chunks
        self._index = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self._pages = {p["page"]: p["text"] for p in pages}
        self._clauses = {c["chunk_id"]: self._find_clause(c) for c in chunks}

    @classmethod
    def load(cls, cfg: dict) -> "Corpus":
        from rag.parse import parse
        from rag.run import make_chunks

        base = _read_run_config(cfg["base_config"])
        esc = _read_run_config(cfg["escalate_config"]) if cfg.get("escalate_config") else None
        if esc is not None:
            check_same_chunks(base, esc)
        for c in (base, esc) if esc is not None else (base,):  # 챗봇 질문의 LLM 리랭킹 결과를 대회 재현용 파일(data/llm_rerank/)에 저장하지 않는다
            if c["retriever"].get("llm_rerank"):
                c["retriever"]["llm_rerank"]["save"] = False
        pages = parse(base["parser"])
        return cls(base, esc, pages, make_chunks(base, pages))

    # ---------- 조항 이름 ----------
    def _find_clause(self, c: dict) -> str | None:
        text = self._pages.get(c["page"], "")
        pos = -1
        for n in (60, 20):
            pos = text.find(c["text"][:n])
            if pos >= 0:
                break
        cutoff = (pos if pos >= 0 else 0) + min(HEAD_WINDOW, len(c["text"]))
        found = [m for m in HEADING.finditer(text) if m.start(1) < cutoff]
        if found:
            return _title(found[-1])
        for p in sorted((p for p in self._pages if p < c["page"]), reverse=True):
            found = list(HEADING.finditer(self._pages[p]))
            if found:
                return _title(found[-1])
        return None

    def clause_title(self, chunk_id: str) -> str | None:
        return self._clauses[chunk_id]

    # ---------- 검색 ----------
    def search(self, query: str, k: int = 5, rider: str | None = None, escalate: bool = False) -> list[dict]:
        """대회 검색으로 Top-k. rider가 있으면 검색어 앞에 특약명을 붙여 rag의 특약 필터가 잡게 한다."""
        if escalate and not self.can_escalate:
            raise ValueError("비상 재검색 설정(escalate_config)이 꺼져 있습니다")
        config = copy.deepcopy(self.escalate_config if escalate else self.base_config)
        config["retriever"]["k"] = k
        q = f"{rider} {query}" if rider else query
        hits = rag_search(config, self.chunks, [q])[0]
        return [self._hit(h) for h in hits]

    def _hit(self, h: dict) -> dict:
        c = self.chunks[self._index[h["chunk_id"]]]
        return {"chunk_id": h["chunk_id"], "text": h["text"], "page": h["page"], "page_end": h["page_end"],
                "rider": c.get("rider"), "clause": self._clauses[h["chunk_id"]], "score": h["score"]}

    def get_clause(self, chunk_id: str) -> dict:
        """조건이 청크 경계에서 잘렸을 때를 위해 앞뒤 청크(같은 특약만)를 겹침 없이 이어 붙인다."""
        i = self._index[chunk_id]  # 없으면 KeyError
        c = self.chunks[i]
        parts = [c]
        if i > 0 and self.chunks[i - 1].get("rider") == c.get("rider"):
            parts.insert(0, self.chunks[i - 1])
        if i + 1 < len(self.chunks) and self.chunks[i + 1].get("rider") == c.get("rider"):
            parts.append(self.chunks[i + 1])
        text = parts[0]["text"]
        for p in parts[1:]:
            text = _merge(text, p["text"])
        return {"chunk_id": chunk_id, "clause": self._clauses[chunk_id], "page": min(p["page"] for p in parts),
                "page_end": max(p["page_end"] for p in parts), "text": text}


_contracts: dict[str, dict] | None = None


def get_contract(customer_id: str) -> dict | None:
    """가짜 고객 계약 정보(chatbot/data/contracts.json). 실제 인물·계약이 아니다."""
    global _contracts
    if _contracts is None:
        _contracts = {c["id"]: c for c in json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))}
    return _contracts.get(customer_id)
