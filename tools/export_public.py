r"""제출용 공개 저장소로 내보내기 (챗봇 계획 Task 11, 2026-12-01 사용자 결정).

이 저장소(rag-contest)는 대회 질문·약관 원문이 git 기록에 있어 비공개로 둔다. 제출(퍼블릭 공개 필수)은
허용 목록의 파일만 골라 새 폴더로 복사하고, 그 폴더를 새 git 저장소로 올린다(기록이 깨끗함).

  venv\Scripts\python.exe -m tools.export_public <대상 폴더> --dry-run   # 복사 없이 점검만
  venv\Scripts\python.exe -m tools.export_public <대상 폴더>             # 걸리는 파일이 없을 때만 복사
  venv\Scripts\python.exe -m tools.export_public <대상 폴더> --clean     # 다시 내보낼 때: .git만 남기고 비운 뒤 복사
공개용 README는 docs/PUBLIC_README.md에 쓰고, 내보낼 때 공개 폴더의 README.md로 복사한다(비공개용 README.md는 공개하지 않음).

검사(하나라도 걸리면 복사하지 않음):
- contest_question: 대회 질문(로컬 submission_template.json의 250개) 문장이 그대로 들어 있음
- policy_text: 약관 원문을 길게(약 100자 이상) 그대로 옮긴 부분이 있음
- api_key: sk-ant- 로 시작하는 키
- email: 이메일 주소(noreply@anthropic.com 제외)
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ALLOW = ["rag/*", "chatbot/*", "configs/*", "tests/*", "tools/*", "evalset/*", "docs/*",
         "requirements.txt", "requirements-lock.txt", "pytest.ini", ".gitignore", ".env.example",
         "baseline.py"]
DENY = ["chatbot/logs/*", "docs/lecture/*", "*/__pycache__/*", "*.pyc",
        # 12/3 사용자 결정: 약관 원문을 길게 인용한 평가 데이터는 공개하지 않는다("대회 원본 데이터 금지").
        # 패턴이라 앞으로 생길 평가셋(eval_set_v3…)·챗봇 결과(v4…)도 자동으로 빠진다. 코드(build_v1.py 등)는 공개.
        "evalset/eval_set_*.json", "evalset/review_v1*.md",
        "chatbot/eval/results/*.json",
        "chatbot/eval/report/*",  # 정성 평가 페이지 원본: data.json 없이는 빈 화면이라 폴더째 뺀다(12/4). 아티팩트로 본다
        "docs/PUBLIC_README.md"]  # 공개용 README 원본은 공개 폴더의 README.md로 따로 복사한다
PUBLIC_README = "docs/PUBLIC_README.md"
# 공개본에서 가릴 비공개 주소(12/4 사용자 결정): 눌러도 열리지 않는 나만 보기 아티팩트와 비공개 작업 저장소.
# 원본 파일은 그대로 두고, 내보낸 사본에서만 바꾼다. 공개용 요약 아티팩트 링크는 남긴다.
# 이 파일도 공개되므로 주소를 그대로 적지 않는다: 아티팩트는 id의 sha256 앞 16자리로, 저장소는 글자를 나눈 정규식으로 찾는다.
PRIVATE_ARTIFACTS = {
    "61c0b8fa08cf8195": "(비공개 아티팩트: 챗봇 평가 원본)",
    "a6537dd61e2d9d9c": "(비공개 아티팩트: 발표 슬라이드, 제출은 PDF)",
}
PRIVATE_REPO_LABEL = "(비공개 작업 저장소)"
_ARTIFACT_RE = re.compile(r"https://claude\.ai/artifact/([A-Za-z0-9]+)")
_PRIVATE_REPO_RE = re.compile(r"(?:https://)?(?:github\.com/)?seokhyu-n/rag[-]contest(?![\w-])")


def _artifact_key(artifact_id: str) -> str:
    return hashlib.sha256(artifact_id.encode()).hexdigest()[:16]


def redact_text(text: str) -> str:
    """비공개 아티팩트 주소와 비공개 저장소 이름을 바꾼 글을 돌려준다."""
    text = _ARTIFACT_RE.sub(lambda m: PRIVATE_ARTIFACTS.get(_artifact_key(m.group(1)), m.group(0)), text)
    return _PRIVATE_REPO_RE.sub(PRIVATE_REPO_LABEL, text)


def redact_private_links(path: Path) -> bool:
    """복사한 파일에서 비공개 주소를 바꾼다. 바꾼 것이 있으면 True. 글자가 아닌 파일은 건너뛴다."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
    except (UnicodeDecodeError, OSError):
        return False
    new = redact_text(text)
    if new == text:
        return False
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new)
    return True

KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
EMAIL_OK = {"noreply@anthropic.com"}
WINDOW, STEP, MIN_HITS = 60, 20, 3  # 정규화한 글 60자 창을 20자마다 확인, 3곳 이상이면 약관 원문을 길게 옮긴 것


def _norm(text: str) -> str:
    from rag.evaluate import normalize

    return normalize(text)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def select_files(tracked: list[str]) -> list[str]:
    def hit(path: str, pats: list[str]) -> bool:
        return any(fnmatch.fnmatch(path, p) for p in pats)

    return sorted(p for p in tracked if hit(p, ALLOW) and not hit(p, DENY))


def policy_index(policy_text: str) -> set[int]:
    t = _norm(policy_text)
    return {hash(t[i:i + WINDOW]) for i in range(0, max(len(t) - WINDOW + 1, 0))}


def _policy_hits(text: str, index: set[int]) -> int:
    t = _norm(text)
    return sum(1 for i in range(0, max(len(t) - WINDOW + 1, 0), STEP) if hash(t[i:i + WINDOW]) in index)


def scan(root: Path, files: list[str], questions: list[str], index: set[int]) -> list[dict]:
    qs = [(q, _squash(q)) for q in questions if q.strip()]
    findings = []
    for rel in files:
        try:
            text = (Path(root) / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # 바이너리 등
        squashed = _squash(text)
        n_q = sum(1 for _, s in qs if s and s in squashed)
        if n_q:
            findings.append({"file": rel, "kind": "contest_question", "detail": f"대회 질문 {n_q}개"})
        if KEY.search(text):
            findings.append({"file": rel, "kind": "api_key", "detail": "sk-ant- 키"})
        emails = sorted({e for e in EMAIL.findall(text) if e.lower() not in EMAIL_OK})
        if emails:
            findings.append({"file": rel, "kind": "email", "detail": f"이메일 {len(emails)}개"})
        hits = _policy_hits(text, index)
        if hits >= MIN_HITS:
            findings.append({"file": rel, "kind": "policy_text", "detail": f"약관 원문 일치 {hits}곳(60자 창)"})
    return findings


def clean_dest(dest: Path) -> None:
    """대상 폴더에서 .git만 남기고 모두 지운다(다시 내보낼 때 지운 파일이 공개 쪽에 남지 않게)."""
    for child in Path(dest).iterdir():
        if child.name == ".git":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def export(root: Path, dest: Path, tracked: list[str], questions: list[str], index: set[int],
           dry_run: bool = False, clean: bool = False) -> list[str]:
    files = select_files(tracked)
    if dry_run:
        return files
    src, out = Path(root).resolve(), Path(dest).resolve()
    if out == src or src in out.parents:  # --clean이 이 저장소를 비우거나, 공개본이 저장소 안에 섞이지 않게
        raise ValueError(f"대상 폴더({out})가 이 저장소({src}) 자체이거나 그 안입니다. 저장소 밖의 폴더를 지정하세요")
    findings = scan(root, files, questions, index)
    readme = Path(root) / PUBLIC_README
    if not readme.exists():
        raise ValueError(f"공개용 README({PUBLIC_README})가 없어 내보내지 않습니다")
    findings += scan(root, [PUBLIC_README], questions, index)
    if findings:  # 검사에 걸리면 지우지도 복사하지도 않는다
        raise ValueError("공개하면 안 되는 내용이 있어 복사하지 않습니다:\n" +
                         "\n".join(f"- {f['file']}: {f['kind']} ({f['detail']})" for f in findings))
    if clean and Path(dest).exists():
        clean_dest(Path(dest))
    for rel in files:
        out = Path(dest) / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(root) / rel, out)
        redact_private_links(out)
    Path(dest).mkdir(parents=True, exist_ok=True)  # 공개용 README가 공개 폴더의 README.md가 된다
    shutil.copy2(readme, Path(dest) / "README.md")
    return files


def _tracked(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root,
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return [line for line in out.splitlines() if line]


def _questions(root: Path) -> list[str]:
    p = root / "submission_template.json"
    return [r["question"] for r in json.loads(p.read_text(encoding="utf-8"))["results"]] if p.exists() else []


def _policy(root: Path) -> str:
    p = root / "baseline_pages.json"
    return "".join(x["text"] for x in json.loads(p.read_text(encoding="utf-8"))) if p.exists() else ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dest")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--clean", action="store_true", help="대상 폴더의 .git만 남기고 비운 뒤 복사")
    args = ap.parse_args(argv)
    tracked, questions, index = _tracked(ROOT), _questions(ROOT), policy_index(_policy(ROOT))
    if not questions:
        print("주의: submission_template.json이 없어 대회 질문 검사를 못 합니다", file=sys.stderr)
    files = select_files(tracked)
    findings = scan(ROOT, files, questions, index)
    if (ROOT / PUBLIC_README).exists():
        findings += scan(ROOT, [PUBLIC_README], questions, index)
    print(f"허용 목록 파일 {len(files)}개 (전체 {len(tracked)}개 중), 공개용 README {'있음' if (ROOT / PUBLIC_README).exists() else '없음'}")
    by_kind: dict[str, list[dict]] = {}
    for f in findings:
        by_kind.setdefault(f["kind"], []).append(f)
    for kind, fs in by_kind.items():
        print(f"\n[{kind}] {len(fs)}개 파일")
        for f in fs:
            print(f"  - {f['file']}: {f['detail']}")
    if args.dry_run:
        print("\ndry-run: 아무것도 복사하지 않았습니다")
        return 0
    export(ROOT, Path(args.dest), tracked, questions, index, clean=args.clean)
    print(f"복사: {len(files)}개 → {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
