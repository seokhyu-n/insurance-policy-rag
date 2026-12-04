"""tools.export_public: 제출용 공개 저장소로 허용 목록의 파일만 복사한다(대회 질문·약관 원문·키는 막음)."""

import pytest

from pathlib import Path

from tools import export_public as ep

ROOT = Path(__file__).resolve().parent.parent

QUESTIONS = ["보험료를 두 달 못 냈는데 계약이 해지됐나요?"]
POLICY = "회사는 피보험자가 보험기간 중 치아관련 질병 또는 재해를 직접적인 원인으로 크라운치료보장개시일 이후에 " \
         "크라운치료를 진단확정 받고, 특약 보험기간 중 해당 치아에 대하여 크라운치료를 받았을 때 보험수익자에게 " \
         "약정한 크라운치료보험금을 지급합니다. 다만 동일한 치아에 대하여 두 번 이상 치료를 받은 경우 최초 1회에 한합니다."


def _repo(tmp_path, files: dict[str, str], public_readme: bool = True):
    if public_readme:  # 내보내기에는 공개용 README(docs/PUBLIC_README.md)가 있어야 한다
        files = {"docs/PUBLIC_README.md": "공개용\n", **files}
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path, sorted(files)


def _scan(root, tracked):
    files = ep.select_files(tracked)
    return files, ep.scan(root, files, QUESTIONS, ep.policy_index(POLICY))


def test_select_files_allow_list():
    tracked = ["rag/run.py", "chatbot/app.py", "chatbot/logs/a.jsonl", "docs/STATE.md", "docs/lecture/w2.txt",
               "runs/run01/submission.json", "data/rewrites/x.json", "submission_template.json", "README.md",
               "docs/PUBLIC_README.md",
               "baseline.py", "baseline_pages.json", ".env", ".env.example", "configs/run01.json", "tests/test_a.py"]
    got = ep.select_files(tracked)
    # 비공개용 README.md와 공개용 원본(docs/PUBLIC_README.md)은 목록에서 빠진다(공개용은 README.md 자리로 따로 복사)
    assert got == sorted(["rag/run.py", "chatbot/app.py", "docs/STATE.md", "baseline.py",
                          ".env.example", "configs/run01.json", "tests/test_a.py"])


def test_denies_contest_question(tmp_path):
    root, tracked = _repo(tmp_path, {"rag/a.py": "x = '보험료를 두 달 못 냈는데  계약이 해지됐나요?'\n"})
    _, findings = _scan(root, tracked)
    assert [(f["file"], f["kind"]) for f in findings] == [("rag/a.py", "contest_question")]


def test_denies_api_key(tmp_path):
    # 이 테스트 파일 자체가 키 검사에 걸리지 않게 문자열을 나눠 쓴다
    root, tracked = _repo(tmp_path, {"docs/n.md": "키: " + "sk-" + "ant-api03-ABCDEFGHIJKLMNOP\n"})
    _, findings = _scan(root, tracked)
    assert findings[0]["kind"] == "api_key"


def test_flags_long_policy_passage_not_short_quote(tmp_path):
    root, tracked = _repo(tmp_path, {"evalset/long.json": POLICY, "evalset/short.json": "크라운치료를 진단확정 받고"})
    _, findings = _scan(root, tracked)
    assert [(f["file"], f["kind"]) for f in findings] == [("evalset/long.json", "policy_text")]


def test_skips_lecture_and_logs(tmp_path):
    root, tracked = _repo(tmp_path, {"docs/lecture/w2.txt": "sk-" + "ant-api03-ABCDEFGHIJKLMNOP", "chatbot/logs/a.jsonl": QUESTIONS[0]})
    files, findings = _scan(root, tracked)
    assert files == [] and findings == []


def test_export_refuses_when_findings(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": QUESTIONS[0]})
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="rag/a.py"):
        ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    assert not dest.exists()


def test_export_copies_clean_files(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n", "runs/x.json": QUESTIONS[0]})
    dest = tmp_path / "out"
    copied = ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    assert copied == ["rag/a.py"] and (dest / "rag/a.py").read_text(encoding="utf-8") == "print(1)\n"


def test_dry_run_copies_nothing(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n"})
    dest = tmp_path / "out"
    assert ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY), dry_run=True) == ["rag/a.py"]
    assert not dest.exists()


def test_env_example_has_only_key_name():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
    assert "ANTHROPIC_API_KEY=" in text and ("sk-" + "ant") not in text


def test_denies_long_quote_files_by_pattern():
    """12/3 사용자 결정: 약관 원문을 길게 인용한 평가셋·챗봇 평가 결과는 허용 목록에 있어도 빼고, 앞으로 생길 것도 패턴으로 뺀다."""
    tracked = ["evalset/eval_set_v1.json", "evalset/eval_set_v1_1.json", "evalset/eval_set_v2.json",
               "evalset/eval_set_v3.json", "evalset/review_v1_1.md", "chatbot/eval/results/v1.json",
               "chatbot/eval/results/v9.json", "evalset/build_v1.py", "evalset/gen_v2.py", "evalset/review_v2.md",
               "chatbot/eval/conversations.json", "chatbot/eval/score.py"]
    assert ep.select_files(tracked) == sorted(["evalset/build_v1.py", "evalset/gen_v2.py", "evalset/review_v2.md",
                                               "chatbot/eval/conversations.json", "chatbot/eval/score.py"])


def test_export_skips_denied_file_even_if_present(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"evalset/eval_set_v2.json": POLICY, "evalset/gen_v2.py": "print(1)\n"})
    dest = tmp_path / "out"
    assert ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY)) == ["evalset/gen_v2.py"]
    assert not (dest / "evalset/eval_set_v2.json").exists()


def test_clean_keeps_git_and_removes_old_files(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n"})
    dest = tmp_path / "out"
    (dest / ".git").mkdir(parents=True)
    (dest / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (dest / "rag").mkdir()
    (dest / "rag" / "old.py").write_text("old\n", encoding="utf-8")
    (dest / "stale.txt").write_text("old\n", encoding="utf-8")
    ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY), clean=True)
    assert (dest / ".git" / "HEAD").exists()
    assert not (dest / "rag" / "old.py").exists() and not (dest / "stale.txt").exists()
    assert (dest / "rag" / "a.py").exists()


def test_without_clean_old_files_stay(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n"})
    dest = tmp_path / "out"
    (dest / "rag").mkdir(parents=True)
    (dest / "rag" / "old.py").write_text("old\n", encoding="utf-8")
    ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    assert (dest / "rag" / "old.py").exists()


def test_clean_not_run_when_findings(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": QUESTIONS[0]})
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY), clean=True)
    assert (dest / "keep.txt").exists()  # 검사에 걸리면 지우지도 않는다


def test_exported_readme_is_public_readme(tmp_path):
    """공개 폴더의 README.md는 docs/PUBLIC_README.md 내용이고, 비공개용 README.md는 나가지 않는다."""
    root, tracked = _repo(tmp_path / "src", {"README.md": "비공개용\n", "docs/PUBLIC_README.md": "공개용 최종 점수 칸\n"})
    dest = tmp_path / "out"
    copied = ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    assert (dest / "README.md").read_text(encoding="utf-8") == "공개용 최종 점수 칸\n"
    assert "README.md" not in copied and "docs/PUBLIC_README.md" not in copied
    assert not (dest / "docs" / "PUBLIC_README.md").exists()


def test_export_requires_public_readme(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"README.md": "비공개용\n", "rag/a.py": "print(1)\n"}, public_readme=False)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="PUBLIC_README"):
        ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    assert not dest.exists()


def test_report_folder_not_exported():
    """정성 평가 페이지 원본은 data.json 없이는 빈 화면이라 폴더째 뺀다(12/4). 정성 평가는 아티팩트로 본다."""
    tracked = ["chatbot/eval/report/index.html", "chatbot/eval/report/build.py", "chatbot/eval/report/__init__.py",
               "chatbot/eval/report/data.json", "chatbot/eval/score.py"]
    assert ep.select_files(tracked) == ["chatbot/eval/score.py"]


def test_refuses_dest_inside_source(tmp_path):
    """--clean이 이 저장소 자체나 그 안의 폴더를 비우지 못하게 거부한다."""
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n"})
    for dest in (root, root / "out", root / "rag"):
        with pytest.raises(ValueError, match="저장소"):
            ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY), clean=True)
    assert (root / "rag" / "a.py").exists()


def test_refuses_dest_inside_source_even_without_clean(tmp_path):
    root, tracked = _repo(tmp_path / "src", {"rag/a.py": "print(1)\n"})
    with pytest.raises(ValueError, match="저장소"):
        ep.export(root, root / "public", tracked, QUESTIONS, ep.policy_index(POLICY))
    assert not (root / "public").exists()


def test_private_links_are_replaced_in_export(tmp_path, monkeypatch):
    """비공개 아티팩트·작업 저장소 주소는 공개본에서 '(비공개 …)'로 바뀌고, 원본 파일은 그대로 둔다(12/4)."""
    monkeypatch.setitem(ep.PRIVATE_ARTIFACTS, ep._artifact_key("SECRET1"), "(비공개 아티팩트: 시험)")
    repo = "github.com/seokhyu-n/rag" + "-contest"
    text = (f"원본 https://claude.ai/artifact/SECRET1 끝\n공개 https://claude.ai/artifact/PUBLIC1\n"
            f"저장소 https://{repo} 와 `seokhyu-n/rag-contest-public`\n")
    root, tracked = _repo(tmp_path / "src", {"docs/STATE.md": text})
    dest = tmp_path / "out"
    ep.export(root, dest, tracked, QUESTIONS, ep.policy_index(POLICY))
    out = (dest / "docs/STATE.md").read_text(encoding="utf-8")
    assert "SECRET1" not in out and "(비공개 아티팩트: 시험)" in out
    assert "https://claude.ai/artifact/PUBLIC1" in out  # 모르는(공개) 링크는 그대로
    assert repo not in out and ep.PRIVATE_REPO_LABEL in out
    assert "rag-contest-public" in out  # 이름이 비슷한 다른 것은 건드리지 않음
    assert (root / "docs/STATE.md").read_text(encoding="utf-8") == text  # 원본 그대로


def test_redaction_code_survives_its_own_export():
    """내보내기 도구도 공개되므로, 자기 자신을 가려도 내용이 바뀌지 않아야 한다(주소를 그대로 적지 않음)."""
    for rel in ["tools/export_public.py", "tests/test_export_public.py"]:
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert ep.redact_text(src) == src, rel


def test_docs_keep_only_the_public_artifact_link():
    """실제 문서를 가린 뒤 남는 아티팩트 링크는 공개용 요약 하나뿐이어야 한다(새 비공개 링크를 적으면 여기서 걸림)."""
    public = {"NRs3jtSQwbLQz7kpLh2Tes"}  # 공개용 "상담 챗봇 평가 요약" (read=public)
    for rel in ["README.md", "docs/PUBLIC_README.md", "docs/STATE.md", "docs/HISTORY.md"]:
        path = ROOT / rel
        if not path.exists():
            continue
        left = set(ep._ARTIFACT_RE.findall(ep.redact_text(path.read_text(encoding="utf-8"))))
        assert left <= public, (rel, left - public)
