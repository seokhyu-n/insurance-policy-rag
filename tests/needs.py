"""테스트가 쓰는 파일이 없을 때 이유를 표시하고 건너뛰는 표시(marker).

비공개 저장소(rag-contest)에는 대회 자료·평가셋·저장된 LLM 결과가 있어 모든 테스트가 돈다.
공개 저장소에는 대회 안내에 따라 이 파일들을 넣지 않으므로(README 참고) 그 테스트만 건너뛴다.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_NOTE = "공개 저장소에는 없는 파일(대회 자료·평가셋·저장된 LLM 결과는 비공개)"


def needs(*paths: str):
    """paths가 모두 있어야 실행한다."""
    missing = [p for p in paths if not (ROOT / p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"{PUBLIC_NOTE}: {', '.join(missing)}")


def needs_any(*paths: str):
    """paths 중 하나라도 있으면 실행한다(예: 파싱은 baseline_pages.json 캐시나 policy.pdf 중 하나로 된다)."""
    ok = any((ROOT / p).exists() for p in paths)
    return pytest.mark.skipif(not ok, reason=f"{PUBLIC_NOTE}: {' 또는 '.join(paths)}")


# 약관 파싱(rag.parse)은 커밋된 캐시 baseline_pages.json이나 policy.pdf가 있어야 된다
needs_policy = needs_any("baseline_pages.json", "policy.pdf")
