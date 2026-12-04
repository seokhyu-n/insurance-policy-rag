"""프롬프트는 chatbot/prompts/<name>.md 파일로 둔다(제출물 '프롬프트' 문서화를 위해 코드와 분리)."""

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


def load(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")
