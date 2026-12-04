# run10 리랭커 비교 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** run08b에서 리랭커만 ko-reranker(run10a) / Qwen3-Reranker-0.6B(run10b)로 바꿔 비교한다.

**Architecture:** 코드 변경 없이 설정만 바꾼다(`retriever.model`). 먼저 두 모델이 지금 CrossEncoder 코드로 맞는 점수를 내는지 작은 확인을 한다.

**Tech Stack:** sentence-transformers 6.3.0 CrossEncoder, 기존 rag 패키지.

**Spec:** `docs/superpowers/specs/2026-12-01-run10-reranker-design.md`

## Global Constraints
- `configs/run10a.json`, `run10b.json`은 `configs/run08b.json`에서 `run_id`와 `retriever.model`만 다르다.
- 본 venv에 새 패키지 설치 없음(모델 가중치만 내려받음).
- 커밋·push는 사용자가 말할 때만.

## Review Focus
- Qwen3 리랭커가 프롬프트 형식 없이 돌아 점수가 엉터리: 작은 확인에서 맞는 문단 점수 > 엉뚱한 문단 점수여야 함 (Task 1).
- GPU 메모리 부족: Run 로그에 오류 없음, 형식 검사 통과 (Task 2).

---

### Task 1: 작은 확인 (모델 점수가 말이 되는가)
- [ ] 질문 "보험료를 연체하면 계약이 어떻게 되나요?"에 대해 납입최고·해지 조항 청크와 무관한 청크를 `rag.retrieve.rerank_scores`로 두 모델에서 채점. Expected: 두 모델 모두 맞는 청크 점수가 더 높다.
- [ ] Qwen 로딩 경고(프롬프트 템플릿 관련)를 확인하고 기록.

### Task 2: Run과 비교
- [ ] 설정 두 개 생성 → `venv\Scripts\python.exe -m rag.run configs/run10a.json --eval evalset/eval_set_v2.json`, run10b도. Expected: 형식 검사 통과.
- [ ] `runs/run10/compare.md`: 점수 표, 실패 단계, 유형별, 개선·악화 문항, 대회 질문 1위 바뀐 수, 검색 시간, GPU 최대 메모리.
- [ ] STATE·HISTORY·RUNS·README·아티팩트 갱신(결정은 사용자 대기), 전체 pytest 통과.
