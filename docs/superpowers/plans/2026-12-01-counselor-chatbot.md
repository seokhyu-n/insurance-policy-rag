# 상담사용 멀티턴 RAG 챗봇 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 대회 검색 시스템을 도구로 쓰는 상담사용 멀티턴 웹 챗봇을 `chatbot/`에 만든다 (8단계 흐름, 조항·쪽 인용, 근거 없으면 되묻기/보류).

**Architecture:** 한 턴 = 단계 함수의 사슬(`chatbot/pipeline.py`). ②재작성·③분류·⑤판정은 Haiku 구조화 출력, ④는 답변 모델이 도구(`search_policy` 등)를 고르는 도구 루프, ⑥⑦은 근거만 담은 **새 요청**에 JSON Schema 출력. 검색은 `rag.retrieve.search`를 설정 파일 경로로 부른다. FastAPI가 HTML 한 장과 JSON API를 낸다.

**Tech Stack:** Python 3.12, anthropic 2.14.0, FastAPI + uvicorn, pytest(가짜 LLM, API 안 부름), 바닐라 JS.

**Spec:** `docs/superpowers/specs/2026-12-01-counselor-chatbot-design.md`

**실행 방식 (사용자 결정 2026-12-01):** Native — superpowers:executing-plans로 한 세션이 Task를 차례로 구현, 끝에 전체 검토 1회. 시작 시점: 대회 검색 고도화를 마친 뒤.

## Global Constraints

- `rag/`의 검색 결과를 바꾸지 않는다. `runs/`·`configs/`의 기존 파일을 고치지 않는다.
- 모델 ID: 재작성·분류·판정·요약 `claude-haiku-5-5`, 답변(도구 루프·답변 생성) `claude-sonnet-5-5`. 모두 `chatbot/config.json`에서 바꿀 수 있다.
- Sonnet 5.5·Haiku 5.5에서 `tool_choice`는 `auto`만 쓴다(`any`/`tool`은 400). `thinking`에 `disabled`를 보내지 않는다(Sonnet 5.5는 400). `temperature`를 보내지 않는다.
- 도구와 `output_config.format`은 한 요청에 같이 쓸 수 있다(claude-api 문서 확인). 다만 설계상 ⑥⑦은 도구 없는 새 요청이다.
- 검색: `base_config` = `configs/run11c.json`, `escalate_config` = `configs/run12b.json`. 다시 검색은 턴당 1회, 도구 호출 상한은 턴당 3회(따로 센다).
- LLM에 보내는 대화: 상태 요약 + 최근 3턴 + 이번 턴 근거. 근거는 `# 질문` 바로 앞.
- 비밀: 키는 `.env`(기존 `rag.llm._api_key()` 재사용). 로그(`chatbot/logs/`)와 LLM 캐시(`cache/`)는 gitignore.
- 테스트는 API·모델 다운로드 없이 돈다(`venv\Scripts\python.exe -m pytest` 전체 통과 유지).
- 평가셋에 대회 질문(`submission_template.json`)을 쓰지 않는다.
- 사용자와 한국어, 코드 주석·프롬프트도 한국어. 커밋은 사용자가 "커밋·push해줘"라고 할 때만(아래 Commit 단계는 그때 묶어서 한다).

## Review Focus

1. **검색 안 한 청크를 인용** → 인용에서 빠지고, `answered`인데 남는 인용이 없으면 `no_evidence`로 바뀐다. (Task 5 `test_validate_drops_unretrieved`, `test_validate_downgrades_without_citations`)
2. **후속 질문이 대명사만 있음("그럼 수술은요?")** → 재작성 입력에 상태·최근 3턴이 들어간다. (Task 4 `test_rewrite_prompt_contains_recent_turns`)
3. **약관 밖 질문** → 검색·답변 모델을 부르지 않고 `out_of_scope`. (Task 6 `test_out_of_scope_skips_search`)
4. **LLM 호출 실패(API 오류·응답 잘림·키 없음)** → 서버가 500으로 죽지 않고 그 턴이 `error` 상태와 메시지로 돌아온다. (Task 6 `test_llm_failure_returns_error_turn`, Task 7 `test_chat_api_llm_error`)
5. **도구 루프가 상한을 넘겨 계속 검색** → 3회에서 끊고 그때까지의 근거로 진행. (Task 2 `test_tool_loop_stops_at_cap`)

---

### Task 1: 뼈대 · 설정 · 검색 코퍼스

**Files:**
- Create: `chatbot/__init__.py`, `chatbot/config.json`, `chatbot/corpus.py`, `chatbot/data/contracts.json`
- Modify: `requirements.txt` (+ `fastapi==<설치된 버전>`), `requirements-lock.txt`(pip freeze), `.gitignore` (+ `chatbot/logs/`)
- Test: `tests/test_chatbot_corpus.py`

**Interfaces:**
- Produces:
  - `chatbot.corpus.load_config(path: str | Path | None = None) -> dict` (기본 `chatbot/config.json`; 키 `base_config`, `escalate_config`, `models: {fast, answer}`, `max_tool_calls: 3`, `recent_turns: 3`)
  - `class Corpus` — `Corpus(base_config: dict, escalate_config: dict, pages: list[dict], chunks: list[dict])`, `Corpus.load(cfg: dict) -> Corpus` (설정 파일을 읽어 `rag.parse.parse` + `rag.run.make_chunks`, 서버 시작 때 한 번)
  - `Corpus.search(query: str, k: int = 5, rider: str | None = None, escalate: bool = False) -> list[Hit]`
  - `Hit = dict` 키: `chunk_id, text, page, page_end, rider, clause, score`
  - `Corpus.clause_title(chunk_id: str) -> str | None`
  - `Corpus.get_clause(chunk_id: str) -> dict` `{chunk_id, clause, page, page_end, text}` (앞뒤 청크 중 같은 rider인 것을 겹침 빼고 이어 붙임)
  - `chatbot.corpus.get_contract(customer_id: str) -> dict | None`

- [ ] **Step 1: 설치** — `venv\Scripts\python.exe -m pip install fastapi` 후 버전을 `requirements.txt`에 고정, `pip freeze > requirements-lock.txt`. 확인: `python -c "import fastapi, httpx"` 성공(TestClient에 httpx 필요, 없으면 같이 설치).
- [ ] **Step 2: 실패하는 테스트** — 작은 가짜 `pages`(2쪽: 1쪽에 `제3조(보험금의 지급사유)` 제목과 본문, 2쪽에 `제4조(보험금 지급에 관한 세부규정)`)와 그것으로 만든 청크로:
  - `test_clause_title_finds_nearest_preceding_heading`: 제4조 본문 청크 → `"제4조(보험금 지급에 관한 세부규정)"`
  - `test_clause_title_none_when_no_heading`
  - `test_search_adds_rider_prefix`: `rag.retrieve.search`를 monkeypatch해 받은 질문을 기록 → `search("입원비", rider="상해입원특약")`이면 넘긴 질문이 `"상해입원특약 입원비"`
  - `test_search_escalate_uses_escalate_config`: `escalate=True`면 escalate 설정의 `run_id`로 호출
  - `test_hits_have_clause_and_rider`
  - `test_get_clause_merges_neighbors_same_rider` (rider가 다른 이웃은 안 붙임)
  - `test_get_contract_known_and_unknown` (`"C001"` → dict, `"X"` → None)
  - `test_load_config_paths_exist`: 기본 설정의 두 경로가 존재
- [ ] **Step 3: 실행해 실패 확인** — `venv\Scripts\python.exe -m pytest tests/test_chatbot_corpus.py -v` → ImportError
- [ ] **Step 4: 구현** — 조항 제목은 청크 첫 쪽까지의 쪽 텍스트를 이어 붙이고, 청크 글이 처음 나오는 위치 앞에서 정규식 `제\d+조(?:의\d+)?\s*\([^)\n]{1,40}\)`의 마지막 일치를 쓴다(제목은 Corpus 생성 때 한 번 계산해 둔다). `escalate_config`가 run12b라 `llm_rerank`가 켜져 있음을 그대로 둔다. `contracts.json`은 가짜 고객 3명(`C001`~`C003`: `name`(가명), `contract_date`, `riders`(약관 목차의 특약명에서 고름), `notes`).
- [ ] **Step 5: 통과 확인** — 같은 명령 PASS, 전체 `venv\Scripts\python.exe -m pytest` PASS
- [ ] **Step 6: 실측(수동)** — `venv\Scripts\python.exe -c "..."`로 `Corpus.load` 시간과 `search` 5회 평균 시간을 재서 `docs/STATE.md`에 적는다. 한 번 검색이 3초를 넘으면 멈추고 사용자에게 보고(설계 4절: `rag/`에 결과가 안 바뀌는 메모리 캐시를 더할지 결정).
- [ ] **Step 7: Commit** — `feat(chatbot): 뼈대, 설정, 검색 코퍼스`

### Task 2: LLM 호출 래퍼 (구조화 출력 · 도구 루프 · 비용 · 캐시)

**Files:**
- Create: `chatbot/llm.py`
- Test: `tests/test_chatbot_llm.py`

**Interfaces:**
- Consumes: `rag.llm._api_key()`
- Produces:
  - `@dataclass Usage(cost_usd: float, input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_write_tokens: int, latency_s: float, cached: bool)`
  - `class LLMError(RuntimeError)`
  - `set_client(client) -> None` (테스트용 가짜 주입, `None`이면 실제 클라이언트)
  - `call_json(model: str, system: str, user: str, schema: dict, max_tokens: int = 2048, effort: str | None = None) -> tuple[dict, Usage]` — `output_config.format` json_schema, system은 `cache_control` 붙인 블록. 디스크 캐시 `cache/chatbot_llm/<sha256>.json`(키: model, system, user, schema, max_tokens, effort). `stop_reason`이 `max_tokens`/`refusal`이거나 API 오류면 `LLMError`.
  - `tool_loop(model: str, system: str, user: str, tools: list[dict], execute: Callable[[str, dict], str], max_calls: int = 3) -> tuple[list[dict], Usage]` — 반환 첫째는 실행한 호출 목록 `[{name, input, output}]`. 캐시하지 않는다. 한 응답의 여러 `tool_use`는 모두 실행하고 `tool_result`를 **한 user 메시지**로 돌려준다. 상한에 닿으면 남은 `tool_use`는 실행하지 않고 끝낸다.
  - 가격표 (100만 토큰당 입력/출력): haiku 0.10/0.50, sonnet 2.0/10.0, opus 4.0/20.0. cache 읽기는 입력가의 0.1배, 쓰기는 1.25배로 계산.
- [ ] **Step 1: 실패하는 테스트** (가짜 클라이언트: `messages.create(**kw)`를 기록하고 준비된 응답을 차례로 돌려줌)
  - `test_call_json_parses_and_caches`: 두 번 부르면 두 번째는 `cached=True`, 클라이언트 호출 1회
  - `test_call_json_sends_output_config_and_cache_control`: 보낸 kwargs에 `output_config.format.type == "json_schema"`, system 블록에 `cache_control`, `temperature`·`thinking.disabled` 없음
  - `test_call_json_raises_on_max_tokens` / `test_call_json_raises_on_refusal`
  - `test_usage_cost`: input 1,000,000·output 0 sonnet → 2.0
  - `test_tool_loop_executes_and_returns_results_in_one_message`: 한 응답에 tool_use 2개 → 다음 요청의 마지막 user 메시지에 tool_result 2개
  - `test_tool_loop_stops_at_cap`: 매번 tool_use만 돌려주는 가짜 → 실행 3회 뒤 종료, 예외 없음
  - `test_tool_loop_tool_choice_auto`: 보낸 `tool_choice`가 없거나 `{"type": "auto"}`
- [ ] **Step 2: 실행해 실패 확인** — `venv\Scripts\python.exe -m pytest tests/test_chatbot_llm.py -v`
- [ ] **Step 3: 구현** — anthropic 2.14 `client.messages.create`. `rag/llm.py`는 고치지 않는다.
- [ ] **Step 4: 통과 확인** — 같은 명령 PASS
- [ ] **Step 5: Commit** — `feat(chatbot): LLM 래퍼 (구조화 출력, 도구 루프, 비용)`

### Task 3: 대화 상태 · 프롬프트 파일

**Files:**
- Create: `chatbot/state.py`, `chatbot/prompts/{rewrite,classify,judge,answer,summary}.md`, `chatbot/prompts.py`
- Test: `tests/test_chatbot_state.py`

**Interfaces:**
- Produces:
  - `@dataclass Session(id: str, customer: dict | None = None, state: dict = field(default_factory=dict), turns: list[dict] = field(default_factory=list))` — turn은 `{question, standalone, status, answer_markdown, citations}`
  - `merge_state(state: dict, update: dict) -> dict` — 문자열 필드는 새 값이 비어 있지 않을 때만 덮어씀, `facts`는 중복 없이 뒤에 추가(최대 10개, 오래된 것부터 버림)
  - `context_markdown(session: Session, n_recent: int = 3) -> str` — `# 고객 계약`(있을 때) / `# 대화 상태` / `# 최근 대화` 구역
  - `prompts.load(name: str) -> str` (`chatbot/prompts/<name>.md`)
- [ ] **Step 1: 실패하는 테스트**
  - `test_merge_state_keeps_old_when_new_empty`, `test_merge_state_facts_dedup_and_cap`
  - `test_context_markdown_only_recent_n`: 턴 5개 → 마지막 3개의 질문만 들어감
  - `test_context_markdown_includes_customer_riders`
  - `test_prompts_exist`: 5개 이름 모두 load 되고 비어 있지 않음, `answer.md`에 `# 원칙`, `# 금지`, `# Output format` 구역 있음
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과 (`tests/test_chatbot_state.py`)
- 프롬프트 내용 요구(설계 6절): system에는 상담 원칙·금지(근거 없으면 답 안 함, 모든 결론에 인용, 추측 금지, 약관 밖 거절), 바뀌는 값(시간·세션 ID) 없음. Few-shot: `classify.md`에 경계 사례(보장여부 vs 지급조건, 절차 vs 약관외) 6개 안팎, `answer.md`에 좋은 답 1·되묻기 1·거절 1. `judge.md`는 Rubric 0=답할 근거 없음, 1=일부 조건만, 2=모든 조건 확인 가능. 예시는 대회·평가셋 질문이 아니라 약관 용어로 새로 쓴다.
- [ ] **Step 5: Commit** — `feat(chatbot): 대화 상태, 프롬프트`

### Task 4: 단계 ②③⑤ (재작성 · 의도 분류 · 근거 판정)

**Files:**
- Create: `chatbot/steps.py`
- Test: `tests/test_chatbot_steps.py`

**Interfaces:**
- Consumes: `chatbot.llm.call_json`, `chatbot.state.context_markdown`, `chatbot.prompts.load`
- Produces:
  - `INTENTS = ("보장여부", "지급조건", "면책", "절차", "약관외", "기타")`
  - `rewrite(session: Session, question: str, model: str) -> tuple[dict, Usage]` → `{standalone_question: str, missing_info: list[str]}`
  - `classify(standalone: str, model: str) -> tuple[dict, Usage]` → `{intent: str (INTENTS 중), rider: str | None}`
  - `judge(standalone: str, hits: list[Hit], model: str) -> tuple[dict, Usage]` → `{score: 0|1|2, reason: str, missing: list[str]}`
  - `evidence_markdown(hits: list[Hit]) -> str` — 근거마다 `[chunk_id] p.{page}~{page_end} {clause}` 머리 + 원문
- [ ] **Step 1: 실패하는 테스트** (`chatbot.llm.call_json`을 monkeypatch해 받은 인자 기록 + 준비된 JSON 반환)
  - `test_rewrite_prompt_contains_recent_turns`: 앞 턴 "골절로 입원…"이 있는 세션에서 "그럼 수술은요?" → user 인자에 "골절"과 "그럼 수술은요?"가 함께 있음
  - `test_classify_schema_enum`: 넘긴 schema의 intent `enum`이 `INTENTS`
  - `test_judge_schema_score_enum`: score `enum`이 `[0,1,2]`
  - `test_evidence_markdown_has_ids_pages_clause`
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** — `feat(chatbot): 재작성, 의도 분류, 근거 판정`

### Task 5: 단계 ④⑥⑦ (도구 정의 · 답변 생성 · 인용 검증)

**Files:**
- Create: `chatbot/answer.py`
- Test: `tests/test_chatbot_answer.py`

**Interfaces:**
- Consumes: Task 1 `Corpus`, `get_contract`; Task 2 `tool_loop`, `call_json`; Task 4 `evidence_markdown`
- Produces:
  - `TOOLS: list[dict]` — `search_policy{query: str, rider: str|null}`, `get_clause{chunk_id: str}`, `get_contract{customer_id: str}`; 모두 `strict: True`, `additionalProperties: False`, description에 언제 부르는지·입력이 무엇인지·턴당 3회 상한을 적는다.
  - `make_executor(corpus: Corpus, collected: dict[str, Hit]) -> Callable[[str, dict], str]` — 실행 결과를 JSON 문자열로 돌려주고, 검색·get_clause로 얻은 청크를 `collected`에 모은다(`k=5`).
  - `ANSWER_SCHEMA: dict` — 설계 6절의 JSON 그대로 (`answer_status` enum `answered|need_info|out_of_scope|no_evidence`; `conditions[].met` enum `yes|no|unknown`; `citations[]{chunk_id, page, clause, quote}`; `follow_up_question`; `customer_script`; `state_update{product_or_rider, topic, facts[]}`), 모든 객체 `additionalProperties: False`
  - `generate(session: Session, standalone: str, intent: dict, hits: list[Hit], judge_result: dict, model: str) -> tuple[dict, Usage]` — 도구 없는 새 요청. user = `context_markdown` → `# 근거 판정` → `# 근거`(evidence_markdown) → `# 질문`(맨 끝)
  - `validate_citations(answer: dict, hits: list[Hit]) -> dict` — 새 dict 반환, 원래 것 안 바꿈
- [ ] **Step 1: 실패하는 테스트**
  - `test_validate_drops_unretrieved`: hits에 없는 `chunk_id` 인용은 빠짐
  - `test_validate_drops_page_out_of_range`: chunk는 있지만 page가 `page..page_end` 밖이면 빠짐
  - `test_validate_downgrades_without_citations`: `answered`인데 남는 인용 0 → `no_evidence`
  - `test_validate_keeps_need_info_without_citations`: `need_info`·`out_of_scope`는 인용 없어도 그대로
  - `test_tools_are_strict`: 모든 TOOLS에 `strict is True`
  - `test_executor_collects_hits`: 가짜 Corpus → `search_policy` 실행 뒤 `collected`에 청크
  - `test_generate_puts_question_last`: call_json에 넘긴 user의 마지막 구역이 `# 질문`
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: Commit** — `feat(chatbot): 도구, 답변 생성, 인용 검증`

### Task 6: 한 턴 파이프라인 (8단계 연결 · 라우팅 · 로그)

**Files:**
- Create: `chatbot/pipeline.py`
- Test: `tests/test_chatbot_pipeline.py`

**Interfaces:**
- Consumes: Task 1~5 전부
- Produces:
  - `run_turn(session: Session, question: str, corpus: Corpus, cfg: dict, log_dir: Path | None = None) -> dict` — 반환 `TurnResult`:
    `{status, answer_markdown, conditions, citations, follow_up_question, customer_script, standalone_question, intent, judge, hits, escalated: bool, tool_calls: list, cost_usd: float, latency_s: float, cache_read_tokens: int, error: str | None}`
    `status`는 ANSWER_SCHEMA의 4개 + `error`. 끝나면 `session.turns`에 추가하고 `session.state = merge_state(...)`. `log_dir`가 있으면 `<log_dir>/<session.id>.jsonl`에 한 줄.
- 라우팅 (이 순서):
  1. `rewrite` → `missing_info`가 있고 상태·계약에서 채울 수 없으면(=비어 있지 않으면) 검색 없이 `need_info`, `follow_up_question`은 missing_info를 이은 짧은 질문. (모든 missing_info에 되묻는 것이 너무 잦은지는 평가로 본다)
  2. `classify` → `약관외`면 검색 없이 `out_of_scope` (답변 모델 호출 없음, 고정 안내 문구)
  3. `tool_loop`(system=answer 모델용 도구 지시, user=context+standalone+intent) → 모은 hits. 도구를 한 번도 안 불렀으면 앱이 `corpus.search(standalone, rider=intent.rider)`를 한 번 부른다(`auto`라 호출 보장이 없으므로)
  4. `judge` → 0점이고 아직 안 했으면 `corpus.search(standalone, rider, escalate=True)` 결과로 hits를 바꾸고 다시 `judge` (`escalated=True`)
  5. `generate` → `validate_citations` → 결과
  6. 어느 단계든 `LLMError`면 `status="error"`, `error`에 메시지, 그때까지 비용 합산
- [ ] **Step 1: 실패하는 테스트** (단계 함수들을 monkeypatch한 가짜로)
  - `test_followup_uses_previous_topic`: 2턴째 rewrite가 받은 세션에 1턴이 들어 있음, 결과 `standalone_question`이 TurnResult에 있음
  - `test_missing_info_asks_back_without_search`: corpus.search·tool_loop 호출 0
  - `test_out_of_scope_skips_search`: corpus.search·tool_loop·generate 호출 0, status `out_of_scope`
  - `test_judge_zero_escalates_once`: judge가 0,0 → escalate 검색 1회, generate는 judge 결과 0으로 호출, `escalated=True`
  - `test_no_tool_call_falls_back_to_search`
  - `test_llm_failure_returns_error_turn`: generate가 LLMError → status `error`, 예외가 밖으로 안 나감
  - `test_turn_appended_and_logged`: tmp_path에 jsonl 1줄, `session.turns` 길이 1
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: 실제 확인(수동, 비용 약 $0.1)** — 스크립트로 p.69 예시 3턴(골절 입원 → 그럼 수술하면 → 통원만 받으면)을 돌려 각 턴의 standalone·status·인용·비용·지연을 출력하고 `docs/STATE.md`에 적는다. 한 턴이 20초를 넘으면 사용자에게 보고.
- [ ] **Step 6: Commit** — `feat(chatbot): 한 턴 8단계 파이프라인`

### Task 7: 웹 (FastAPI + HTML 한 장)

**Files:**
- Create: `chatbot/app.py`, `chatbot/static/index.html`
- Test: `tests/test_chatbot_app.py`

**Interfaces:**
- Consumes: `run_turn`, `Session`, `Corpus`, `get_contract`
- Produces:
  - `create_app(corpus: Corpus | None = None, cfg: dict | None = None) -> FastAPI` (테스트는 가짜 corpus를 넣는다; None이면 시작 때 `Corpus.load`)
  - `GET /` → index.html, `GET /api/customers` → `[{id, name, riders}]`
  - `POST /api/session {customer_id?: str}` → `{session_id}`
  - `POST /api/chat {session_id: str, message: str}` → TurnResult (`hits`는 `chunk_id, page, page_end, clause, rider, text`만). 모르는 session_id는 404, 빈 message는 422
  - `POST /api/session/{id}/end` → Task 9 전까지는 `{"summary": null}`
  - 실행: `venv\Scripts\python.exe -m uvicorn chatbot.app:app --port 8000` (모듈 끝에 `app = create_app()`을 지연 생성으로: 테스트 import 때 모델을 부르지 않게)
- 화면(설계 8절 그림): 왼쪽 대화(상태 아이콘 ✅❓⛔⚠, 조건 대조 표, 결론, `[1]` 인용 번호, 📞 고객 안내, 작은 글씨로 검색어·의도), 오른쪽 이번 턴 근거(번호, p.쪽, 조항, 원문, 인용된 것 강조), 아래 판정 점수·지연·비용, 위 고객 선택과 상태 요약, 상담 종료 버튼. 답변을 기다리는 동안 입력 막고 "찾는 중…" 표시. 마크다운은 간단 변환(굵게·목록·표)만 직접 하거나 marked(cdnjs, 버전 고정)를 쓴다.
- [ ] **Step 1: 실패하는 테스트** (`fastapi.testclient.TestClient`, `chatbot.app.run_turn`을 가짜로)
  - `test_index_served`, `test_session_then_chat`, `test_chat_unknown_session_404`, `test_chat_empty_message_422`
  - `test_chat_api_llm_error`: 가짜 run_turn이 status `error` 반환 → 200과 그 본문(서버 안 죽음)
  - `test_import_does_not_load_models`: `import chatbot.app`이 `Corpus.load`를 부르지 않음
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: 화면 확인(수동)** — 서버를 띄우고 브라우저 창(Claude 브라우저 패널)으로 3턴 대화, 고객 선택, 근거 패널, 되묻기·약관 밖 질문 표시를 눈으로 확인하고 스크린샷을 사용자에게 보낸다.
- [ ] **Step 6: Commit** — `feat(chatbot): 웹 화면과 API`

### Task 8: 멀티턴 평가셋 · 평가 실행

**Files:**
- Create: `chatbot/eval/__init__.py`, `chatbot/eval/gen.py`, `chatbot/eval/conversations.json`, `chatbot/eval/review.md`, `chatbot/eval/__main__.py`, `chatbot/eval/results/` (결과 JSON 커밋)
- Test: `tests/test_chatbot_eval.py`

**Interfaces:**
- Consumes: `run_turn`, `Session`, `Corpus`, `rag.evaluate.bigram_coverage`, `chatbot.llm.call_json`
- Produces:
  - 평가셋 형식: `[{id: "d01", customer_id?: str, turns: [{question, expected_status, expected_standalone, evidence_quote?: str, rider?: str}]}]` — 대화 10개, 3~4턴, 유형(후속 이어받기, 특약 바꾸기, 정보 부족→되묻기, 약관 밖, 면책). `evidence_quote`는 `policy.pdf` 원문에 그대로 있는 문장
  - `score_turn(turn: dict, result: dict) -> dict` → `{status_ok: bool, hit5: bool | None, citation_ok: bool | None}` (hit5: hits 중 하나에 `bigram_coverage(evidence_quote, text) >= 0.7`, citation_ok: 인용한 청크 중 하나가 같은 기준을 만족; evidence_quote 없으면 None)
  - LLM 판정(Haiku): 재작성 품질 0·1·2(standalone vs expected_standalone), 답변 품질 Rubric 0·1·2(근거 충실·조건 대조·인용). 프롬프트는 `chatbot/prompts/eval_*.md`
  - 실행: `venv\Scripts\python.exe -m chatbot.eval --version v1 [--note "무엇을 바꿨나"]` → `chatbot/eval/results/v1.json`(턴별 결과·점수·비용) + 요약 출력(상태 정확도, Hit@5, 인용 정확도, 재작성·답변 평균, 총비용, 평균 지연)
- [ ] **Step 1: 실패하는 테스트** — `test_score_turn_status_and_hit`, `test_score_turn_none_without_quote`, `test_conversations_schema`(파일이 있으면: 대화 ≥10, 각 ≥3턴, expected_status가 enum 안, evidence_quote가 있으면 `rag.parse.parse("pymupdf4llm")` 쪽 텍스트를 `rag.evaluate.normalize`한 것 안에 들어 있음)
- [ ] **Step 2~4:** 실패 확인 → `score_turn`·실행기 구현 → 통과
- [ ] **Step 5: 초안 생성** — `gen.py`가 Sonnet으로 약관 쪽 텍스트를 보여 주고 대화 초안을 만든다(대회 질문 금지 문구 포함, 비용 출력). `review.md`에 대화별 표를 만들어 **사용자 검토를 요청하고 기다린다**(사용자가 고친/뺀 것을 반영).
- [ ] **Step 6: v1 평가** — `python -m chatbot.eval --version v1` 실행, 결과를 사용자에게 설명
- [ ] **Step 7: Commit** — `feat(chatbot): 멀티턴 평가셋과 평가 실행 (v1)`

### Task 9: 선택 과제 (상담 요약 · cache 측정 표시)

**Files:**
- Modify: `chatbot/app.py` (`/end`), `chatbot/static/index.html`, `chatbot/pipeline.py`(없음 — cache 토큰은 이미 TurnResult에 있음)
- Create: `chatbot/summary.py`
- Test: `tests/test_chatbot_summary.py`

**Interfaces:**
- Produces: `summarize(session: Session, model: str) -> tuple[dict, Usage]` → `{confirmed: list[str], guided: list[str], todo: list[str]}`; `/end`가 이를 돌려주고 `chatbot/logs/<id>.summary.json`에 저장
- [ ] **Step 1: 실패하는 테스트** — `test_summarize_uses_all_turns`(요약은 최근 3턴이 아니라 전체 턴), `test_end_endpoint_returns_summary`
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과. 화면 아래에 턴별 `cache_read_tokens`와 누적 cache 적중 비율을 표시(Prefix cache 측정, 설계 6절)
- [ ] **Step 5: Commit** — `feat(chatbot): 상담 요약, cache 측정 표시`

### Task 10: 문서 · 정성 평가 아티팩트 · 마무리

**Files:**
- Modify: `README.md`(챗봇 절: 실행 방법 두 PC 공통, 구조, 사용 모델, 프롬프트 위치, 평가 명령, 비용), `docs/STATE.md`, `docs/HISTORY.md`, `CLAUDE.md`(챗봇 실행 한 줄)
- Create: `chatbot/eval/HISTORY.md`(버전별 바꾼 것 하나와 점수 표 — 개선 히스토리)

- [ ] **Step 1:** README 챗봇 절 작성. 실행 명령은 실제로 돌려 본 것만 적는다.
- [ ] **Step 2:** 정성 평가 결과(턴별 질문·답·상태·자동 점수·사람 메모)와 개선 히스토리를 새 Claude 아티팩트로 만든다(진행 현황 아티팩트와 별개, 제출물). 사람 메모 칸은 사용자가 채운다.
- [ ] **Step 3:** 전체 테스트 `venv\Scripts\python.exe -m pytest` PASS, 서버 실행 확인, 대회 제출 파일이 그대로인지 `git status`로 `runs/`·`configs/` 변경 없음 확인
- [ ] **Step 4:** 진행 현황 아티팩트 최신화(CLAUDE.md 규칙), STATE·HISTORY 갱신
- [ ] **Step 5: Commit** — `docs(chatbot): 실행 방법, 평가 결과, 개선 히스토리`

### Task 11: 제출용 공개 저장소로 내보내기 (2026-12-01 추가, 사용자 결정)

제출 안내: 코드는 GitHub 퍼블릭 저장소, 대회 원본 데이터 금지(받는 방법만 README), `.env.example`만, 개인정보 제거, README에 과제 소개·실행 방법. 이 저장소는 비공개로 두고 허용 목록만 새 저장소로 복사한다(새 git 기록).

**Files:**
- Create: `tools/export_public.py`, `.env.example`(키 이름만: `ANTHROPIC_API_KEY=`), `tests/test_export_public.py`

**Interfaces:**
- `ALLOW: list[str]` — glob 목록: `rag/**`, `chatbot/**`(단 `chatbot/logs/` 제외), `configs/**`, `tests/**`, `tools/**`, `evalset/**`(검사 통과 시), `docs/**`(단 `docs/lecture/` 제외), `README.md`, `requirements*.txt`, `pytest.ini`, `.gitignore`, `.env.example`, `baseline.py`(rag가 씀)
- `DENY_PATTERNS` — 대회 질문 문자열(`submission_template.json`이 로컬에 있으면 그 250개 질문)과 약관 원문 덩어리, `sk-ant-`, 이메일 정규식
- `export(dest: Path, dry_run: bool = False) -> list[str]` — 허용 파일을 dest로 복사하고 복사한 목록 반환. 복사할 파일 중 하나라도 DENY에 걸리면 아무것도 복사하지 않고 `ValueError`(걸린 파일·이유 목록)
- 실행: `venv\Scripts\python.exe -m tools.export_public <대상 폴더> [--dry-run]`

- [ ] **Step 1: 실패하는 테스트** — `test_denies_contest_question`(tmp에 대회 질문이 든 허용 경로 파일 → ValueError), `test_denies_api_key`, `test_skips_lecture_and_logs`, `test_dry_run_copies_nothing`
- [ ] **Step 2~4:** 실패 확인 → 구현 → 통과
- [ ] **Step 5: dry-run 점검** — 실제 저장소에 `--dry-run`을 돌려 걸리는 파일을 사용자에게 보여 준다. `rag/`가 `baseline.TEMPLATE`(대회 파일)를 읽는 곳, `baseline_pages.json` 없을 때 PDF를 다시 파싱하는 동작, `evalset/`의 약관 인용 문장이 공개해도 되는지는 **사용자가 정한다**
- [ ] **Step 6:** 공개 저장소용 README(과제 소개, 대회 자료 받는 방법, API로 다시 만드는 방법과 비용, 챗봇 실행 방법)
- [ ] **Step 7:** 새 저장소 만들기·공개·push는 사용자 확인 후 (바깥에 보이는 작업). 공개 뒤 링크를 레포 링크 시트에 적는 것은 사용자가 한다
