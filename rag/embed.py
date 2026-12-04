"""3단계 임베딩: sentence-transformers. e5 계열은 passage:/query: 접두어. 청크 임베딩은 디스크 캐시."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "emb"
_models: dict = {}
PREFIX_RULE_VERSION = "1"  # 접두어 규칙(e5: passage:/query:)을 바꾸면 올린다 (캐시 무효화)


def _model(name: str):
    if name not in _models:
        from sentence_transformers import SentenceTransformer

        # None: GPU 있으면 GPU, 없으면 CPU. RAG_EMBED_DEVICE=cpu면 임베딩만 CPU에서 돌린다(12/3: GPU 6GB인 학원 PC에서
        # KURE와 bge 리랭커가 같이 올라가면 메모리가 꽉 차 아주 느려짐 → 임베딩은 CPU, 리랭커만 GPU)
        _models[name] = SentenceTransformer(name, device=os.environ.get("RAG_EMBED_DEVICE") or None)
    return _models[name]


def _is_e5(name: str) -> bool:
    return "e5" in name.lower().split("/")[-1]


def _encode(model: str, texts: list[str], prefix: str) -> np.ndarray:
    pre = prefix if _is_e5(model) else ""
    emb = _model(model).encode([pre + t for t in texts], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    return np.asarray(emb, dtype=np.float32)


def env_tag() -> str:
    """임베딩 결과에 영향을 주는 환경: 패키지 버전, 장치, 접두어 규칙 버전. 바뀌면 캐시를 새로 만든다."""
    import sentence_transformers
    import torch

    device = os.environ.get("RAG_EMBED_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")  # _model과 같은 기준
    return f"st{sentence_transformers.__version__}-torch{torch.__version__}-{device}-prefix{PREFIX_RULE_VERSION}"


def cache_path(model: str, texts: list[str]) -> Path:
    """캐시 키 = 모델 이름 + 환경(env_tag) + 청크 내용. 셋 중 하나라도 다르면 다른 파일."""
    h = hashlib.sha256(env_tag().encode("utf-8"))
    h.update(b"\x01")
    h.update("\x00".join(texts).encode("utf-8"))
    return CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}_{h.hexdigest()[:16]}.npy"


def embed_passages(model: str, texts: list[str]) -> np.ndarray:
    path = cache_path(model, texts)
    if path.exists():
        return np.load(path)
    emb = _encode(model, texts, "passage: ")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")  # 같은 폴더에 임시 저장 후 교체
    np.save(tmp, emb)
    os.replace(tmp, path)
    return emb


def embed_queries(model: str, texts: list[str]) -> np.ndarray:
    return _encode(model, texts, "query: ")
