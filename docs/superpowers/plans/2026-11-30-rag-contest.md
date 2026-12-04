# 보험 약관 RAG 대회 실행 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 대회 제출 파일을 설정 하나로 재현하는 검색 파이프라인과, 리더보드 채점을 흉내 내는 자체 평가 도구를 만들고 Baseline(run01)을 기록한다. 그 뒤 Run 반복의 기반이 된다.

**Architecture:** `rag/` 패키지가 파싱 → 청킹 → 임베딩 → 검색 → 제출 파일 생성을 맡고, Run마다 `configs/runNN.json` 설정 하나로 `runs/runNN/`에 결과를 남긴다. 벡터 검색은 Chroma 대신 numpy 전수 코사인 계산으로 바꿔 같은 설정이면 항상 같은 결과가 나오게 한다 (청크 수백 개라 속도 문제 없음). 자체 평가는 `rag/evaluate.py`가 정답 근거 문장의 2-gram 포함률(70%)과 쪽 겹침으로 판정한다.

**Tech Stack:** Python 3.12 (venv), pymupdf4llm, langchain-text-splitters, sentence-transformers (intfloat/multilingual-e5-small), numpy, anthropic (claude-sonnet-5-5는 평가셋 생성에만), pytest

**Spec:** `docs/superpowers/specs/2026-11-30-rag-contest-design.md`

## Global Constraints

- passage 하나 최대 500자, 질문당 contexts 정확히 5개, id q001~q250, 파일 3MB 이하
- 자체 평가 정답 판정: 정답 근거 문장 2-gram의 70% 이상이 passage 하나에 들어 있고, passage 쪽 범위(page~page_end)가 `gold_pages`와 겹칠 것
- 대회 질문 250개는 유형 분포 통계 외에는 개선 판단에 쓰지 않는다. 대회 질문을 LLM 예시로 쓰지 않는다. 정답 하드코딩 금지
- 모든 코드는 CPU만으로 돌아간다. GPU가 있으면 sentence-transformers가 자동으로 쓰게 둔다 (`device=None`)
- LLM 호출은 `rag/llm.py`를 거치고 입력 해시로 캐시한다 (`cache/llm/`). 대회 기간 전체 API 비용 상한 $20
- API 키는 `.env`의 `ANTHROPIC_API_KEY`. 키를 출력하거나 커밋하지 않는다
- 수업 실습 파일(`search.py`, `answer.py`, `eval.py`, `eval2_*.py`, `baseline.py` 등)은 수정하지 않는다. `baseline.py`의 함수는 import해서 재사용할 수 있다
- 각 Task는 사용자에게 무엇을 왜 하는지 설명하고 같이 보면서 진행한다 (사용자의 학습이 목표)

## Review Focus

1. 정답 근거 문장(Docling 파싱)과 passage(pymupdf4llm 파싱)의 줄바꿈·띄어쓰기·마크다운 기호(`**`, `#`, `-`, `|`) 차이 → 같은 내용이면 정답으로 판정돼야 한다 (Task 3 `test_coverage_ignores_whitespace_and_markdown`)
2. 두 쪽에 걸친 passage → 끝 쪽이 정답 쪽이어도 쪽 겹침으로 인정돼야 한다 (Task 3 `test_page_overlap_uses_page_end`)
3. 특약끼리 같은 문장 → 다른 쪽(다른 특약)의 같은 문장은 오답이어야 한다 (Task 3 `test_same_text_wrong_page_is_miss`)
4. 정답 근거가 파싱 텍스트에 아예 없음 → 실패 단계 "파싱 누락"으로 분류돼야 한다. 검색 탓으로 잘못 잡히면 안 된다 (Task 7 `test_stage_parse_missing`)
5. 정답 passage가 Top-5 안에 두 번 이상 있음 → MRR은 첫 정답 순위로 한 번만 계산 (Task 3 `test_mrr_counts_first_hit_only`)

---

### Task 1: 환경 복구

**Files:**
- Create: `requirements.txt`, `pytest.ini`, `tests/__init__.py`
- Modify: `.gitignore` (추가: `cache/`, `runs/*/emb.npy`)

**Interfaces:**
- Produces: `venv\Scripts\python.exe`로 `baseline.py --check`와 `pytest`가 돈다. `policy.pdf`, `submission_template.json`이 루트에 있다

- [ ] **Step 1: venv 생성** — `python -m venv venv` (Python 3.12). pip은 항상 `venv\Scripts\python.exe -m pip`로 실행한다
- [ ] **Step 2: 패키지 설치** — `pymupdf4llm langchain-text-splitters sentence-transformers numpy anthropic pytest` 설치. 수업 실습 재현용으로 `chromadb rank_bm25 kiwipiepy` 도 설치 (docling·markitdown은 필요해질 때 설치)
- [ ] **Step 3: `requirements.txt` 작성** — 위 패키지를 설치된 버전으로 고정 (`==`). 학원 PC에서 `pip install -r requirements.txt`로 같은 환경을 만든다
- [ ] **Step 4: 대회 자료 받기** — `https://rag-contest.asmr-cove.workers.dev/files/policy.pdf` → `policy.pdf`. `submission_template.json`은 저장소에 있으므로 받은 파일과 내용이 같은지만 확인한다
- [ ] **Step 5: 확인**

Run: `venv\Scripts\python.exe baseline.py --check`
Expected: `형식 검사: 필수 항목 모두 통과`

Run: `venv\Scripts\python.exe -m pytest`
Expected: `no tests ran` (오류 없이 종료)

- [ ] **Step 6: Commit** — `requirements.txt pytest.ini tests/__init__.py .gitignore`, 메시지 `chore: 환경 재현용 requirements와 pytest 설정`

### Task 2: Run 기록 시작 (리더보드 제출은 나중에)

> 사용자 결정 (2026-11-30): 오늘(11/30)은 리더보드에 제출하지 않는다. 12/1부터 제출한다. run01은 오늘 업로드하지 않고 LB 칸을 비워 둔다. 참고치로 공식 Baseline(rag_baseline.zip) MRR@5 0.53을 메모에 적는다.

**Files:**
- Create: `docs/RUNS.md`, `docs/HISTORY.md`

**Interfaces:**
- Produces: `docs/RUNS.md` 표 형식 (이후 모든 Run이 한 줄씩 추가)

```markdown
| Run | 날짜 | 바꾼 것 (한 가지) | 자체 MRR@5 | 자체 Hit@1 | 자체 Hit@5 | LB MRR@5 | LB Hit@1 | LB Hit@5 | 검색 시간(s/문항) | API 비용($) | 메모 |
```

- [ ] **Step 1: (생략) 리더보드 업로드는 하지 않는다.** 나중에 제출할 때는 사용자가 직접 업로드한다 (Claude는 업로드하지 않는다)
- [ ] **Step 2: `docs/RUNS.md`에 run01 행 기록** — 바꾼 것: "Baseline: pymupdf4llm + Recursive 500/100 + e5-small Vector Top-5". LB 칸은 비우고 메모에 "미제출, 공식 Baseline 참고치 MRR@5 0.53". 자체 점수 칸은 Task 7에서 채운다
- [ ] **Step 3: `docs/HISTORY.md` 첫 항목** — 날짜 · 한 일 · 결정 · 다음 할 일 (최신 항목이 맨 위)
- [ ] **Step 4: Commit** — `docs: Run 기록 표 시작 (run01 Baseline)`

### Task 3: 자체 채점 함수

**Files:**
- Create: `rag/__init__.py`, `rag/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Produces:
  - `normalize(text: str) -> str` — 공백류 전부 제거, 마크다운 기호 `*#|>` 와 줄 맨 앞 `- ` 제거
  - `bigram_coverage(gold: str, passage: str) -> float` — `normalize` 후 gold 2-gram 집합 중 passage 2-gram 집합에 있는 비율 (0~1)
  - `is_correct(hit: dict, item: dict, threshold: float = 0.7) -> bool` — `hit`: `{"text", "page", "page_end"}`, `item`: `{"evidence_quote", "gold_pages"}`. 포함률 ≥ threshold 이고 `range(page, page_end+1)` 와 `gold_pages` 가 겹치면 True
  - `score(results: list[list[dict]], items: list[dict], k: int = 5) -> dict` — 반환 `{"mrr@5", "hit@1", "hit@5", "n", "first_hit_rank": list[int|None]}`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_coverage_identical():
    assert bigram_coverage("보험금을 지급합니다", "보험금을 지급합니다") == 1.0

def test_coverage_ignores_whitespace_and_markdown():
    gold = "치아 전체를 금속 등의 재료로 씌우는 치료를 말합니다."
    passage = "## 제2조의5\n- 치아 전체를 금속 등의 재\n료로 **씌우는** 치료를 말합니다."
    assert bigram_coverage(gold, passage) == 1.0

def test_coverage_partial_below_threshold():
    assert bigram_coverage("가나다라마바사아자차", "가나다라") < 0.7

def test_page_overlap_uses_page_end():
    hit = {"text": "같은 문장입니다", "page": 38, "page_end": 39}
    assert is_correct(hit, {"evidence_quote": "같은 문장입니다", "gold_pages": [39]})

def test_same_text_wrong_page_is_miss():
    hit = {"text": "같은 문장입니다", "page": 120, "page_end": 120}
    assert not is_correct(hit, {"evidence_quote": "같은 문장입니다", "gold_pages": [39]})

def test_mrr_counts_first_hit_only():
    item = {"evidence_quote": "정답 문장", "gold_pages": [1]}
    good = {"text": "정답 문장", "page": 1, "page_end": 1}
    bad = {"text": "무관", "page": 9, "page_end": 9}
    s = score([[bad, good, good, bad, bad]], [item])
    assert s["mrr@5"] == 0.5 and s["hit@1"] == 0.0 and s["hit@5"] == 1.0
    assert s["first_hit_rank"] == [2]
```

- [ ] **Step 2: 실패 확인** — `venv\Scripts\python.exe -m pytest tests/test_evaluate.py -v` → FAIL (import 오류)
- [ ] **Step 3: `rag/evaluate.py` 구현** (위 Interfaces 시그니처 그대로)
- [ ] **Step 4: 통과 확인** — 같은 명령 → 6 passed
- [ ] **Step 5: Commit** — `feat: 리더보드 규칙을 흉내 낸 자체 채점 함수`

### Task 4: 평가셋 v1

**Files:**
- Create: `evalset/build_v1.py`, `evalset/eval_set_v1.json`
- Test: `tests/test_evalset.py`

**Interfaces:**
- Consumes: `eval2/eval_set.json` (40문항), `eval2/analysis.json` (문항별 `audit.verdict`)
- Produces: `evalset/eval_set_v1.json` — 리스트, 항목 `{"id", "question", "type", "evidence_quote", "gold_pages", "rider": None, "source": "eval2"}`. `type`은 eval2의 `question_type`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_v1_excludes_bad_audit():
    items = load("evalset/eval_set_v1.json")
    ids = {it["id"] for it in items}
    assert len(items) == 35
    assert not ids & {"e02", "e05", "e07", "e08", "e35"}

def test_v1_fields_complete():
    for it in load("evalset/eval_set_v1.json"):
        assert it["evidence_quote"].strip() and it["gold_pages"]
        assert set(it) == {"id", "question", "type", "evidence_quote", "gold_pages", "rider", "source"}
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_evalset.py -v` → FAIL (파일 없음)
- [ ] **Step 3: `evalset/build_v1.py` 구현 후 실행** — audit verdict가 `ok`가 아닌 문항(e02, e05, e07, e08, e35) 제외
- [ ] **Step 4: 통과 확인** — 2 passed
- [ ] **Step 5: Commit** — `feat: 평가셋 v1 (eval2 감수 통과 35문항)`

### Task 5: 특약 지정 문항 추가 (평가셋 v1.1)

**Files:**
- Create: `rag/llm.py`, `evalset/gen_rider.py`, `evalset/eval_set_v1_1.json`, `evalset/review_v1_1.md`
- Test: `tests/test_llm.py`, `tests/test_rider.py`

**Interfaces:**
- Consumes: `baseline_pages.json` (쪽별 텍스트 294쪽, `[{"page", "text"}]`), `evalset/eval_set_v1.json`
- Produces:
  - `rag/llm.py`: `call(model: str, system: str, user: str, schema: dict | None = None, max_tokens: int = 1024) -> dict` — 반환 `{"text": str, "json": dict | None, "cached": bool, "cost_usd": float}`. 캐시 키 = sha256(model+system+user+schema), 저장 `cache/llm/<key>.json`. 키는 `.env`에서 읽고 출력하지 않는다
  - `evalset/gen_rider.py`: `rider_of_page(text: str) -> str | None` — 쪽 바닥글의 특약명 (예: `특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형) 165` → `특정임플란트치조골이식술치료보장특약A10`)
  - `evalset/eval_set_v1_1.json`: v1 35문항 + 특약 지정 20문항 (`id` r01~r20, `type` "특약지정", `rider` 특약명, `source` "gen_rider")

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_llm_cache_hit_skips_network(tmp_path, monkeypatch):
    # 첫 호출은 가짜 클라이언트로 응답을 만들고, 두 번째 호출은 캐시에서 읽어 cached=True, 네트워크 호출 0회

def test_rider_of_page_footer():
    t = "...본문...\n특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형) 165 \n"
    assert rider_of_page(t) == "특정임플란트치조골이식술치료보장특약A10"

def test_rider_of_page_main_terms_is_none():
    assert rider_of_page("보통약관 본문 ...\nThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) 38") is None

def test_v1_1_rider_items_valid():
    items = load("evalset/eval_set_v1_1.json")
    r = [it for it in items if it["source"] == "gen_rider"]
    assert len(items) == 55 and len(r) == 20
    for it in r:
        assert it["rider"] in it["question"]                      # 질문에 특약명이 들어 있다
        page_text = pages[it["gold_pages"][0]]
        assert normalize(it["evidence_quote"]) in normalize(page_text)  # 근거는 약관 원문 그대로
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_llm.py tests/test_rider.py -v` → FAIL
- [ ] **Step 3: `rag/llm.py`, `rider_of_page` 구현** — 비용은 응답 `usage`와 1주차 자료 단가(sonnet 입력 $2, 출력 $10 / 100만 토큰)로 계산
- [ ] **Step 4: `gen_rider.py` 실행** — 특약 쪽 중 본문이 300자 이상인 쪽을 seed 42로 20쪽 고르고 (특약마다 최대 3쪽), 쪽 텍스트만 주고 `claude-sonnet-5-5`가 Structured Outputs로 `{question, evidence_quote}`를 만든다. 질문은 고객 말투, 특약명 포함, 근거 문장을 베끼지 않기 (강의자료 p.48 요령). `evidence_quote`가 원문에 없으면 그 쪽은 버리고 다음 후보로
- [ ] **Step 5: 통과 확인** — 4 passed. 실행 비용 출력 (예상 $0.5 미만)
- [ ] **Step 6: 사람 검토** — 사용자와 함께 5문항을 읽고 `evalset/review_v1_1.md`에 문항별 판정(OK/수정/제외)과 이유 기록. 제외된 문항은 다시 생성
- [ ] **Step 7: Commit** — `feat: 특약 지정 문항 20개를 더한 평가셋 v1.1` (`cache/`는 커밋하지 않음)

### Task 6: 설정 기반 파이프라인과 run01 재현

**Files:**
- Create: `rag/parse.py`, `rag/chunk.py`, `rag/embed.py`, `rag/retrieve.py`, `rag/run.py`, `configs/run01.json`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `baseline.py`의 `validate(path, template_path)`, `passed(checks)` (import해서 형식 검사 재사용)
- Produces:
  - 설정 `configs/run01.json`: `{"run_id": "run01", "parser": "pymupdf4llm", "chunker": {"method": "recursive", "size": 500, "overlap": 100}, "embedder": "intfloat/multilingual-e5-small", "retriever": {"method": "vector", "k": 5}}`
  - `rag.parse.parse(parser: str) -> list[dict]` — `[{"page": int, "text": str}]`. `pymupdf4llm`은 `baseline_pages.json` 캐시가 있으면 그것을 쓴다
  - `rag.chunk.chunk(pages: list[dict], method: str, size: int, overlap: int) -> list[dict]` — `[{"chunk_id", "text", "page", "page_end"}]`. `recursive`는 `baseline.chunk`와 같은 결과
  - `rag.embed.embed_passages(model: str, texts: list[str]) -> np.ndarray`, `embed_queries(model: str, texts: list[str]) -> np.ndarray` — e5 계열이면 `passage: `/`query: ` 접두어, 정규화된 벡터. 청크 임베딩은 `cache/emb/<모델>_<청크해시>.npy`에 캐시
  - `rag.retrieve.search(config: dict, chunks: list[dict], questions: list[str]) -> list[list[dict]]` — 질문마다 hit `{"chunk_id", "text", "page", "page_end", "score"}` k개, numpy 전수 코사인
  - CLI: `venv\Scripts\python.exe -m rag.run configs/run01.json [--eval evalset/eval_set_v1_1.json]` → `runs/run01/submission.json`, `runs/run01/retrieval.json`, 실행 시간 출력. 같은 설정을 두 번 돌리면 `submission.json`이 바이트 단위로 같다

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_recursive_chunks_match_baseline():
    pages = parse("pymupdf4llm")
    assert chunk(pages, "recursive", 500, 100) == baseline.chunk(pages)

def test_chunks_within_500_chars():
    assert max(len(c["text"]) for c in chunk(parse("pymupdf4llm"), "recursive", 500, 100)) <= 500

def test_run01_submission_valid_and_close_to_baseline():
    # rag.run 으로 run01 실행 → baseline.validate 필수 항목 모두 통과
    # 기존 submission.json(Chroma)과 Top-1 passage가 250문항 중 245개 이상 같다

def test_run_is_deterministic():
    # 같은 설정 두 번 실행 → submission.json 바이트 동일
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_pipeline.py -v` → FAIL
- [ ] **Step 3: `rag/parse.py`, `rag/chunk.py`, `rag/embed.py`, `rag/retrieve.py`, `rag/run.py` 구현** (위 시그니처 그대로)
- [ ] **Step 4: 통과 확인** — 4 passed (첫 실행은 임베딩 계산으로 수 분 걸릴 수 있음)
- [ ] **Step 5: Commit** — `feat: 설정 기반 검색 파이프라인, run01 Baseline 재현` (`runs/run01/submission.json`, `retrieval.json`, `configs/run01.json` 포함)

### Task 7: 자체 평가 리포트와 실패 단계 분석

**Files:**
- Create: `rag/report.py`
- Modify: `rag/run.py` (`--eval` 옵션에서 `report.write` 호출)
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `rag.evaluate.score`, `is_correct`, `bigram_coverage`; `rag.retrieve.search` (후보 50개를 다시 뽑아 단계 판정)
- Produces:
  - `rag.report.stage(item: dict, pages: list[dict], chunks: list[dict], candidates: list[dict], top5: list[dict]) -> str` — 문항의 실패 단계 하나: `"ok"`(Top-5 정답), `"parse_missing"`(정답 쪽 파싱 텍스트에 포함률 70% 미달), `"chunk_split"`(파싱엔 있으나 정답을 70% 담은 청크가 없음), `"not_in_candidates"`(그런 청크가 후보 50개 안에 없음), `"ranked_out"`(후보 50개 안엔 있으나 Top-5 밖)
  - `rag.report.write(run_dir: Path, items, results, stages, timing) -> dict` — `runs/runNN/eval.json`(지표, 유형별 지표, 문항별 첫 정답 순위·단계)과 `runs/runNN/eval.html`(요약표, 단계별 문항 수, 문항별 Top-5와 정답 근거 비교) 작성, 지표 dict 반환

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_stage_parse_missing():
    item = {"evidence_quote": "약관에 없는 문장", "gold_pages": [3]}
    pages = [{"page": 3, "text": "전혀 다른 내용"}]
    assert stage(item, pages, chunks=[], candidates=[], top5=[]) == "parse_missing"

def test_stage_chunk_split():
    # 정답 문장이 쪽 텍스트엔 있지만 두 청크로 나뉘어 어느 청크도 70%를 못 담음 → "chunk_split"

def test_stage_ranked_out():
    # 정답 청크가 candidates 7번째에 있고 top5엔 없음 → "ranked_out"

def test_stage_ok():
    # top5 안에 정답 → "ok"
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_report.py -v` → FAIL
- [ ] **Step 3: `rag/report.py` 구현, `rag/run.py`에 연결**
- [ ] **Step 4: 통과 확인** — 4 passed, 전체 `pytest` 통과
- [ ] **Step 5: run01 자체 평가 실행** — `venv\Scripts\python.exe -m rag.run configs/run01.json --eval evalset/eval_set_v1_1.json`. 사용자와 `runs/run01/eval.html`을 같이 보고, 단계별 실패 수를 확인한다
- [ ] **Step 6: `docs/RUNS.md` run01 자체 점수 칸 채우기** — 리더보드 점수가 없으므로 공식 Baseline 참고치(MRR@5 0.53)와 비교만 메모한다. 자체 평가와 리더보드가 같은 방향으로 움직이는지는 첫 리더보드 제출 때 run01 자체 점수와 함께 확인한다
- [ ] **Step 7: Commit** — `feat: 자체 평가 리포트와 실패 단계 분석, run01 자체 점수`

### Task 8: 실행 문서와 상태 갱신

**Files:**
- Create: `README.md`
- Modify: `docs/STATE.md`, `docs/HISTORY.md`, `CLAUDE.md` (`@docs/STATE.md` 가져오기 추가, `docs/RUNS.md` 안내)

- [ ] **Step 1: `README.md`** — 환경 만들기(venv, requirements, `.env`), 대회 자료 받기, Run 실행 명령, 평가 명령, 폴더 구조, 사용 모델·도구·설정 (대회 규칙상 필수 기록)
- [ ] **Step 2: `docs/STATE.md` 덮어쓰기 (30줄 이내)** — 지금 상태, 다음 할 일(run02 진단부터), 막힌 점, 실행 방법
- [ ] **Step 3: 확인** — 새 터미널에서 README 순서대로 `pytest`와 run01 재실행이 되는지 확인
- [ ] **Step 4: Commit 후 push** — `docs: README와 작업 상태 갱신`. push는 사용자 확인 후

---

## 이후: Run 반복 (run02~)

이 계획의 Task가 끝나면 설계 5장의 B 방식으로 반복한다. Run은 미리 정하지 않고, 매번 직전 Run의 `eval.html` 실패 단계 분포를 보고 정한다.

한 Run의 순서:
1. **진단** — 직전 Run의 단계별 실패 수와 실패 문항을 보고, 가장 큰 원인을 사용자에게 제안
2. **설명** — 바꿀 것 하나와 원리, 기대 효과 설명 → 동의
3. **구현** — 새 설정 `configs/runNN.json` (필요하면 `rag/`에 방법 추가, 테스트 함께). 부품 교체 단계는 후보 2~4개를 같은 평가셋으로 비교하고, 비교 결과를 `runs/runNN/compare.md`에 남긴다
4. **평가** — `python -m rag.run configs/runNN.json --eval evalset/eval_set_v1_1.json`
5. **판단** — 좋아졌으면 다음 Run의 기준으로 채택. 리더보드 제출은 12/1부터 사용자가 직접 한다 (하루 5회). `docs/RUNS.md` 한 줄, `docs/HISTORY.md` 항목, `docs/STATE.md` 갱신, 커밋

run01 리포트를 보기 전이지만 이미 보이는 후보 (진단 결과에 따라 순서가 바뀐다):
- passage에 쪽 바닥글(특약명·쪽 번호)과 `221215220000000284` 같은 문서 코드가 섞여 있다 → 정제
- 수업 실습 eval2에서 리랭커가 정답을 Top-5 밖으로 밀어냈다 (후보 20개 안 38/40 → Top-5 21/40)
- 특약 지정 질문(대회 질문의 27%)에 특약 필터·메타데이터
- 마지막 날(12/4) 후반은 최종 설정 고정, README·RUNS.md 정리
