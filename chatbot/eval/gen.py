"""멀티턴 평가 대화 초안 만들기 (Sonnet). 사람이 review.md를 보고 고치거나 뺀다.

  venv\\Scripts\\python.exe -m chatbot.eval.gen

- 대화마다 유형(후속 이어받기, 특약 바꾸기, 정보 부족→되묻기, 약관 밖, 면책, 절차, 고객 계약 활용)과
  그 유형에 맞는 약관 쪽 텍스트를 보여 주고 3~4턴 대화를 만들게 한다.
- 대회 질문(submission_template.json)은 보여 주지도 쓰지도 않는다. 근거는 약관 원문에서만.
- evidence_quote가 약관 원문(정규화)에 그대로 없으면 비우고 review.md에 표시한다(사람 검토).
"""

from __future__ import annotations

import json
from pathlib import Path

from chatbot.llm import call_json
from rag.evaluate import normalize
from rag.parse import parse

EVAL_DIR = Path(__file__).resolve().parent
MODEL = "claude-sonnet-5-5"

# (id, 유형, 고객, 보여 줄 쪽 범위, 만들 대화 안내)
SPECS = [
    ("d01", "후속 이어받기", None, (117, 128), "크라운치료 보장 여부를 묻고, '그럼 ~면요?'처럼 대상을 생략한 후속 질문으로 치아 개수·같은 치아 재치료 등을 이어 묻는다."),
    ("d02", "후속 이어받기", None, (83, 95), "보철치료(브릿지·틀니 등) 보장을 묻고, 생략된 후속 질문으로 지급 한도·감액을 이어 묻는다."),
    ("d03", "후속 이어받기", None, (149, 162), "임플란트 치료 보험금을 묻고, 생략된 후속 질문으로 치조골이식술·지급 횟수를 이어 묻는다."),
    ("d04", "특약 바꾸기", None, (117, 125), "크라운치료 질문 뒤에 '그럼 보철치료 특약은요?'처럼 같은 쟁점을 다른 특약으로 바꿔 묻는다. 두 번째 특약 질문의 근거는 아래 두 번째 텍스트(보철치료)에서."),
    ("d05", "면책", None, (117, 130), "보험금을 지급하지 않는 사유(보장개시일 전 진단, 고의 등)를 묻고 후속 질문으로 예외를 묻는다."),
    ("d06", "절차", None, (32, 60), "보통약관의 청약 철회, 보험금 청구 서류, 계약 해지·부활 같은 절차를 이어 묻는다."),
    ("d07", "정보 부족→되묻기", None, (117, 125), "첫 질문은 '이 치료 보험금 얼마예요?'처럼 무엇을 묻는지 알 수 없어 되물어야 하고(expected_status need_info, evidence_quote 빈 문자열), 다음 턴에 상담사가 치료 종류를 알려 주면 답할 수 있게 이어진다."),
    ("d08", "약관 밖", None, (32, 45), "약관 질문 사이에 다른 회사 상품 비교, 보험료 할인 이벤트, 가입 권유 같은 약관 밖 질문(expected_status out_of_scope, evidence_quote 빈 문자열)을 섞는다. 약관 밖 턴은 1~2개."),
    ("d09", "고객 계약 활용", "C003", (205, 214), "가상 고객 C003(크라운치료보장특약A10, 특정신체부위·질병보장제한부 인수특약 가입, 부담보 조건)의 부담보(보장 제한) 부위 치료가 보장되는지와 그 기간을 이어 묻는다. 질문에 특약 이름을 직접 쓰지 않아도 된다."),
    ("d10", "고객 계약 활용", "C002", (149, 160), "가상 고객 C002(임플란트 특약, 계약일 2025-11-02, 가입 1년 이내)가 지금 임플란트를 하면 감액되는지, 보장개시일이 언제인지를 이어 묻는다."),
]

SYSTEM = """당신은 보험 상담 챗봇 평가용 멀티턴 대화를 만듭니다. 콜센터 상담사가 고객과 통화하며 챗봇에 묻는 상황입니다.

# 규칙
- 3~4턴. 두 번째 턴부터는 실제 상담사처럼 앞 대화를 생략해서 묻는다("그럼", "그거", "같은 치아면요?").
- 질문은 일상적인 말로(약관 문장을 그대로 베끼지 않는다).
- expected_standalone: 앞 대화를 반영해 혼자 읽어도 되는 검색용 질문(약관 용어 사용).
- expected_status: answered(근거로 답할 수 있음), need_info(무엇을 묻는지조차 몰라 되물어야 함), out_of_scope(약관으로 답할 수 없는 질문), no_evidence(약관 질문이지만 이 약관에 근거가 없음).
- evidence_quote: answered 턴은 아래 약관 텍스트에서 답의 근거가 되는 문장 일부를 **한 글자도 바꾸지 않고 그대로** 20~80자 복사한다. 표·기호가 섞인 줄은 피한다. 다른 턴은 빈 문자열.
- rider: 근거가 특약 조항이면 그 특약 이름, 보통약관이면 null.
- 정답을 지어내지 않는다. 텍스트에 없는 내용을 묻는 answered 턴을 만들지 않는다."""

SCHEMA = {
    "type": "object",
    "properties": {"turns": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "expected_status": {"type": "string", "enum": ["answered", "need_info", "out_of_scope", "no_evidence"]},
                       "expected_standalone": {"type": "string"}, "evidence_quote": {"type": "string"},
                       "rider": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "required": ["question", "expected_status", "expected_standalone", "evidence_quote", "rider"],
        "additionalProperties": False}}},
    "required": ["turns"],
    "additionalProperties": False,
}


def _pages_text(pages: dict[int, str], lo: int, hi: int) -> str:
    return "\n\n".join(f"===== p.{p} =====\n{pages[p]}" for p in range(lo, hi + 1) if p in pages)


def main() -> None:
    pages = {p["page"]: p["text"] for p in parse("pymupdf4llm")}
    full = normalize("".join(pages[p] for p in sorted(pages)))
    convs, flags, cost = [], [], 0.0
    for cid, typ, cust, (lo, hi), guide in SPECS:
        text = _pages_text(pages, lo, hi)
        if cid == "d04":
            text += "\n\n# 두 번째 텍스트(보철치료보장특약A10)\n" + _pages_text(pages, 83, 90)
        user = f"# 대화 유형\n{typ}\n\n# 안내\n{guide}\n\n# 약관 텍스트 (p.{lo}~{hi})\n{text}"
        out, u = call_json(MODEL, SYSTEM, user, SCHEMA, max_tokens=16000, effort="medium")
        cost += u.cost_usd
        for t in out["turns"]:
            q = t["evidence_quote"].strip()
            if q and normalize(q) not in full:
                flags.append(f"{cid}: 원문에 없는 evidence_quote를 비움 → {q[:60]}")
                t["evidence_quote"] = ""
                t["quote_missing"] = True
        convs.append({"id": cid, "type": typ, "customer_id": cust, "turns": out["turns"]})
        print(f"{cid} {typ}: {len(out['turns'])}턴 (누적 ${cost:.3f})", flush=True)
    (EVAL_DIR / "conversations.json").write_text(json.dumps(convs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_review(convs, flags)
    print(f"저장: conversations.json, review.md (총 ${cost:.3f}, 원문 불일치 {len(flags)}건)")


def write_review(convs: list[dict], flags: list[str]) -> None:
    lines = ["# 챗봇 멀티턴 평가셋 검토 (초안: Sonnet 5.5)", "",
             "턴마다 확인: ① 질문이 자연스러운가 ② 기대 상태가 맞는가 ③ 기대 독립 질문이 앞 대화를 맞게 이어받았나 "
             "④ 근거 문장이 정말 답의 근거인가. 고칠 것·뺄 것을 표 오른쪽 '검토' 칸이나 대화로 알려 주세요.", ""]
    if flags:
        lines += ["## 자동 점검: 약관 원문에 그대로 없어 비운 근거", *[f"- {f}" for f in flags], ""]
    for c in convs:
        cust = f", 가상 고객 {c['customer_id']}" if c.get("customer_id") else ""
        lines += [f"## {c['id']} · {c['type']}{cust}", "", "| 턴 | 질문 | 기대 상태 | 기대 독립 질문 | 근거 문장(특약) | 검토 |", "|---|---|---|---|---|---|"]
        for i, t in enumerate(c["turns"], 1):
            ev = t["evidence_quote"] or ("⚠ 원문에 없음" if t.get("quote_missing") else "-")
            rider = f" ({t['rider']})" if t.get("rider") else ""
            cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {i} | {cell(t['question'])} | {t['expected_status']} | {cell(t['expected_standalone'])} | {cell(ev)}{cell(rider)} |  |")
        lines.append("")
    (EVAL_DIR / "review.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
