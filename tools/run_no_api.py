"""API를 절대 부르지 않고 rag.run을 실행한다 (12/3 무료 구조 실험용).

  venv\\Scripts\\python.exe tools/run_no_api.py configs/run26a.json --eval evalset/eval_set_v2.json

rag.llm이 Anthropic 클라이언트를 만들려는 순간(= 네트워크로 API를 부르기 직전) 실행 전체를 멈춘다.
바꾼 검색어·HyDE·LLM 리랭킹이 저장 파일(data/)이나 응답 캐시에 있으면 클라이언트를 만들지 않으므로 그대로 돈다.
rag.rewrite·rag.hyde는 API 오류가 나면 조용히 원래 질문으로 대신 검색하는데(결과가 몰래 바뀜),
SystemExit는 그 except에 잡히지 않아 바로 멈춘다. 잘못된 키를 넣는 것보다 확실하다.
"""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag.llm  # noqa: E402


def _blocked():
    raise SystemExit("API 호출 시도 → 중단 (저장 파일에 없는 질문이 있음). 실행하지 않았습니다.")


rag.llm._client = _blocked
sys.argv = ["rag.run", *sys.argv[1:]]
runpy.run_module("rag.run", run_name="__main__")
