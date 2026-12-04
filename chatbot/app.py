"""상담사용 웹 챗봇 서버 (FastAPI). 화면은 chatbot/static/index.html 한 장.

실행: venv\\Scripts\\python.exe -m uvicorn chatbot.app:app --port 8000  →  http://127.0.0.1:8000
서버를 켤 때 검색 코퍼스와 모델을 한 번 불러온다(학원 PC 약 30초). 그 전에는 import만으로 모델을 부르지 않는다.
"""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from chatbot.corpus import CONTRACTS_PATH, Corpus, get_contract, load_config
from chatbot.pipeline import run_turn
from chatbot.state import Session

STATIC = Path(__file__).resolve().parent / "static"
LOG_DIR = Path(__file__).resolve().parent / "logs"
MAX_MESSAGE = 2000


class NewSession(BaseModel):
    customer_id: str | None = None


class ChatIn(BaseModel):
    session_id: str
    message: str = Field(max_length=MAX_MESSAGE)

    @field_validator("message")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("질문이 비어 있습니다")
        return v.strip()


def create_app(corpus=None, cfg: dict | None = None, log_dir: Path | None = LOG_DIR) -> FastAPI:
    state: dict = {"corpus": corpus, "cfg": cfg or load_config(), "sessions": {}}
    lock = threading.Lock()  # GPU(검색 모델)를 한 번에 한 턴만 쓴다

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["corpus"] is None:
            state["corpus"] = Corpus.load(state["cfg"])
            state["corpus"].search("보험금 지급사유")  # 모델을 미리 올려 첫 질문이 느리지 않게
        yield

    app = FastAPI(title="상담사용 약관 챗봇", lifespan=lifespan)

    def _session(sid: str) -> Session:
        s = state["sessions"].get(sid)
        if s is None:
            raise HTTPException(404, "상담 세션이 없습니다. 새 상담을 시작하세요")
        return s

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/customers")
    def customers():
        rows = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
        return [{k: c[k] for k in ("id", "name", "riders", "contract_date")} for c in rows]

    @app.post("/api/session")
    def new_session(body: NewSession):
        customer = None
        if body.customer_id:
            customer = get_contract(body.customer_id)
            if customer is None:
                raise HTTPException(400, f"없는 고객 {body.customer_id}")
        sid = uuid.uuid4().hex[:12]
        state["sessions"][sid] = Session(sid, customer=customer)
        return {"session_id": sid}

    @app.get("/api/session/{sid}")
    def get_session(sid: str):
        s = _session(sid)
        return {"session_id": s.id, "customer": s.customer, "state": s.state, "turns": s.turns}

    @app.post("/api/chat")
    def chat(body: ChatIn):  # 동기 함수: FastAPI가 스레드에서 돌려 서버가 멈추지 않는다
        s = _session(body.session_id)
        with lock:
            r = run_turn(s, body.message, state["corpus"], state["cfg"], log_dir=log_dir)
        return {**r, "state": s.state}

    @app.post("/api/session/{sid}/end")
    def end_session(sid: str):
        _session(sid)
        return {"summary": None}  # 상담 요약은 Task 9

    return app


class _LazyApp:
    """uvicorn chatbot.app:app 이 처음 부를 때 앱을 만든다(import만으로는 설정·모델을 읽지 않음)."""

    _app: FastAPI | None = None

    async def __call__(self, scope, receive, send):
        if self._app is None:
            self._app = create_app()
        await self._app(scope, receive, send)


app = _LazyApp()
