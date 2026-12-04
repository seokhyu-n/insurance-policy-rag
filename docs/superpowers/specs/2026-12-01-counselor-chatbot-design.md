# 상담사용 멀티턴 RAG 챗봇 설계 (2주차 추가 과제)

작성 2026-12-01 (학원 PC). 구현은 대회 검색 고도화를 마친 뒤 한다(사용자 결정).
"(내 결정)"이라고 표시한 것은 사용자가 "설계 다 해줘"라고 맡겨서 Claude가 정한 것이다. 사용자가 바꿀 수 있다.

## 1. 무엇을, 왜

- **누가:** 콜센터·지점 보험 상담사. 고객과 통화하면서 실시간으로, 같은 고객 건을 여러 번 이어 묻는다 (강의자료 p.65).
- **무엇:** 상담사 질문에 약관(`policy.pdf`, 신한우리아이치아보험 PlusⅢ 294쪽) 근거로 답하는 **웹** 챗봇. 앞 대화를 이어받고, 근거 조항·쪽을 화면에 함께 보여 준다.
- **핵심 원칙:** 약관에 근거가 없으면 답하지 않는다. 모든 답변에 조항과 쪽을 붙인다.
- **사용자 목표:** 강의자료 p.66의 8단계를 모두 구현하고, 핵심(멀티턴·근거 인용·되묻기)은 단단하게.

## 2. 목표 · 하지 않을 것 · 실패로 볼 것

**목표 (필수 조건, p.70)**
1. 대회 검색 시스템을 도구(Function calling)로 연결
2. 3턴 이상 이어지는 멀티턴 대화
3. 모든 답변에 조항·쪽 인용
4. 근거가 없으면 답변 보류 또는 되묻기
5. 1주차 기법 최대한 활용 (p.68 표 전부: System/User 분리, Markdown 템플릿, Few-shot, Chaining, CoT, Rubric, 정보 부족 처리, Structured Outputs, Function calling, Context Engineering, Prefix cache, 평가·개선)

**제출물 (p.70):** 동작하는 웹 서비스, 정성 평가 결과와 개선 히스토리(엑셀 또는 Claude 아티팩트), 문서(실행 방법·구조·사용 모델·프롬프트).

**선택 과제 (p.71) 중 넣을 것 (내 결정):** 고객 안내 멘트(답변 JSON에 필드 하나라 싸다), 상담 이력 자동 요약(상담 종료 버튼), Prefix cache 측정(로그에 cache 읽은 토큰 기록). 스트리밍·근거 하이라이트는 필수를 다 한 뒤 여유가 있으면.

**하지 않을 것**
- 대회 검색 코드(`rag/`)의 검색 결과를 바꾸는 수정, `runs/`·`configs/`의 기존 파일 수정
- 로그인·다중 사용자·DB·인터넷 배포 (사용자 결정: 내 PC에서 실행해 시연. 학원·집 PC 모두 같은 방법으로 실행)
- 실제 고객 개인정보 (계약 정보는 가짜 예시만)

**실패로 볼 것 (동작해도)**
- 근거에 없는 내용을 지어내 답함, 또는 검색하지 않은 조항·쪽을 인용함
- "그럼 수술은요?" 같은 후속 질문에서 앞 대화의 대상(골절 등)을 잃음
- 약관 밖 질문(예: 보험료 할인 이벤트, 다른 회사 상품)에 답을 지어냄
- 한 턴이 너무 느려 통화 중에 쓸 수 없음 (목표: 보통 20초 이내, 확인 필요)

## 3. 제약

- 실행은 각자 PC 로컬(`http://127.0.0.1:8000`). 두 PC에서 같은 방법: `git pull` → venv에 `requirements-lock.txt` 설치 → `.env` 키 → `policy.pdf` → 서버 실행. 로그(`chatbot/logs/`)는 PC마다 따로(gitignore), 평가 결과(`chatbot/eval/results/`)와 평가셋은 커밋해 두 PC가 공유한다.
- 마감 모름 → 핵심(멀티턴·인용 검증·되묻기·8단계)을 먼저, 선택 과제(고객 안내 멘트·상담 요약·cache 측정)는 그 뒤.
- 평가셋 초안(Sonnet)은 사용자가 직접 검토한다(사용자 승낙).

- 검색은 기존 `rag/` 재사용 (`rag.run.make_chunks`, `rag.retrieve.search`). 이 PC(학원, RTX 3050 6GB)에는 KURE-v1이 아직 없어 첫 실행 때 약 2.2GB를 받는다.
- 저장된 LLM 결과(`data/rewrites`, `data/llm_rerank`)는 대회·평가셋 질문 것뿐이라 챗봇의 새 질문은 매번 API를 부른다.
- API 키는 `.env` (커밋 금지). 테스트는 API를 부르지 않는다(가짜 LLM).
- 대회 규칙과 별개로, 챗봇 평가셋은 대회 질문(`submission_template.json`)을 쓰지 않는다.
- 두 PC를 오가므로 모든 결정·진행은 저장소 문서에 남긴다.

## 4. 검색 방식: 고른 것과 이유

| 후보 | 구성 | 질문 1개당 검색 비용 | 비고 |
|---|---|---|---|
| A | `configs/run11c.json` (Haiku 다시 쓰기 → BM25+벡터 → bge 리랭커) | 약 $0.0001 | LB 0.8615, 빠름 |
| B | `configs/run12b.json` (A + Opus 리랭킹) | 약 $0.018 (run12a 345문항 $6.34에서 나눔) | LB 0.9160, Opus 1회만큼 느림 |
| **C (채택, 내 결정)** | 평소 A, 근거 판정 0점이면 B로 한 번 더 | 평균은 그 사이 | p.67 "근거 부족 → 다시 검색" 흐름과 맞음 |

- 챗봇 설정 `chatbot/config.json`에 `base_config`(기본 `configs/run11c.json`)와 `escalate_config`(기본 `configs/run12b.json`)를 **파일 경로로** 적는다. 대회 쪽에서 더 좋은 run이 나오면 이 경로만 바꾼다. 챗봇 코드는 그대로.
- run11c 안의 Haiku 다시 쓰기는 챗봇의 2단계(멀티턴 재작성)와 일부 겹친다. 처음엔 설정 그대로 쓰고, 빼는 게 나은지는 평가로 정한다(Run 하나에 하나만 바꿈).
- 청크는 서버 시작 때 한 번 만든다. **확인 필요:** `_hybrid`가 호출마다 BM25 색인을 다시 만들고 임베딩 캐시를 읽는다. 한 번 검색에 몇 초 걸리는지 먼저 잰다. 느리면 검색 결과가 바뀌지 않는 메모리 캐시를 `rag/`에 더한다(대회 제출 파일 바이트 동일 확인 + 테스트).

## 5. 한 턴의 흐름 (p.66 8단계)

```
상담사 질문 + 대화 상태 + (선택) 고객 계약
 ① 입력 정리        앱: 상태 요약 + 최근 3턴만 꺼냄 (Context Engineering)
 ② 질의 재작성      Haiku 5.5, Structured Output {standalone_question, missing_info[]}
 ③ 의도 분류        Haiku 5.5, Few-shot, {intent: 보장여부|지급조건|면책|절차|약관외|기타, rider?}
      └ 약관외 → 검색 없이 "답변 불가" 안내로 바로 ⑦
 ④ 약관 검색        답변 모델이 도구 search_policy / get_clause / get_contract 호출 (Function calling)
                    앱이 실제 실행, 호출 상한 3회
 ⑤ 근거 판정        Haiku 5.5, Rubric 0·1·2 {score, reason, missing[]}
      └ 0점: (아직 안 했으면) B 구성으로 다시 검색 → 다시 판정 → 그래도 0이면 되묻기
 ⑥ 답변 생성        답변 모델, 지급 조건을 하나씩 대조(CoT) 후 결론, 조항·쪽 인용
 ⑦ 구조화 출력      JSON Schema로 고정 (아래 6절)
 ⑧ 화면             대화 + 오른쪽 근거 원문 패널
```

- 단계를 함수로 나눈다(Decomposition · Chaining). 각 단계 입출력을 턴 로그에 남겨 평가·디버깅에 쓴다.
- ②에서 `missing_info`(예: 어느 특약인지, 사고 시점)가 답에 꼭 필요하고 상태·계약에서도 못 채우면, 검색 전에 되묻는다. "추측하지 말고 필요한 것만 짧게"(p.69).

## 6. 모델·프롬프트·출력

**모델 (내 결정, 바꿀 수 있음)**
- ②③⑤: `claude-haiku-5-5` — 짧은 분류·변환이라 빠르고 싸다. 대회에서 이미 Haiku로 다시 쓰기를 해 봤다.
- ④⑥⑦ 답변 모델: `claude-sonnet-5-5` (사용자: 예산이 조금 빠듯함 → Opus의 절반 가격으로 시작). Opus 5.5는 나중에 평가 Run 하나로 비교할 후보.
- 한 턴 예상 비용(추측, 구현 후 실측): Sonnet 입력 약 6천 토큰 + 출력 약 1천 토큰 → 약 $0.02~0.03, B로 다시 검색하면 +$0.02. 평가 1회(약 35턴) 약 $1 안팎.
- 비용 아끼기: 챗봇 LLM 호출도 `rag/llm.py`처럼 디스크 캐시를 둔다. 평가를 다시 돌릴 때 바뀌지 않은 단계는 돈이 들지 않는다. 화면에 턴별 비용, 평가 끝에 총비용을 보여 준다.

**프롬프트 (p.68)**
- system: 상담 원칙·금지 사항(근거 없으면 답 안 함, 인용 필수, 추측 금지, 약관 밖 거절), Markdown 구역 `# 역할 · # 원칙 · # 금지 · # Output format`, Few-shot(좋은 답변 1, 되묻기 1, 거절 1).
- user: `# 대화 상태`(요약) → `# 최근 대화`(3턴) → `# 근거`(검색 결과, chunk_id·쪽·조항·원문) → `# 질문`(맨 끝, 근거 가까이).
- 프롬프트는 `chatbot/prompts/*.md` 파일로 두고 문서에 그대로 보여 준다(제출물 "프롬프트").
- Prefix cache: tools → system → few-shot을 고정 순서로 앞에 두고 `cache_control`. 매 턴 `usage.cache_read_input_tokens`를 로그에 남긴다. 시간·세션 ID 같은 바뀌는 값은 system에 넣지 않는다.

**답변 JSON (Structured Outputs)**
```json
{
  "answer_status": "answered | need_info | out_of_scope | no_evidence",
  "conditions": [{"condition": "...", "met": "yes|no|unknown", "chunk_id": "..."}],
  "answer_markdown": "상담사용 답변 (조건 대조 → 결론)",
  "citations": [{"chunk_id": "...", "page": 123, "clause": "제3조(보험금의 지급사유)", "quote": "짧은 원문"}],
  "follow_up_question": "need_info일 때 고객에게 물을 것 (짧게)",
  "customer_script": "고객에게 말할 쉬운 문장",
  "state_update": {"product_or_rider": "...", "topic": "...", "facts": ["..."]}
}
```
- **인용 검증(앱):** `citations`의 `chunk_id`가 이번 턴에 실제로 검색된 것인지, 쪽이 그 청크 쪽 범위 안인지 확인한다. 아니면 그 인용을 빼고, `answered`인데 남는 인용이 없으면 `no_evidence`로 바꾼다. "검색 안 한 조항 인용"을 코드로 막는다.
- **확인 필요:** 도구(tools)와 `output_config.format`을 한 요청에 같이 쓸 수 있는지. 안 되면 ④(도구 루프)와 ⑥⑦(구조화 답변)을 두 번의 호출로 나눈다.

**도구 (Function calling, `strict: true`)**
- `search_policy(query, k=5, rider?)`: 4절 구성으로 검색, 조항·쪽·원문·점수 반환
- `get_clause(chunk_id)`: 그 청크 앞뒤 청크를 합쳐 조항 전체 원문을 돌려줌(조건이 잘린 경우)
- `get_contract(customer_id)`: 가짜 고객 계약 정보(가입 특약, 계약일, 가입 금액). **(내 결정)** 강의자료에 `get_contract`가 나오지만 데이터 설명은 없어 확인하지 못했다. 손으로 만든 가짜 고객 3명(`chatbot/data/contracts.json`)으로 넣고, 화면에서 고객을 고르면 대화 상태에 붙는다. 필요 없으면 뺀다.

**조항 이름:** 청크에는 쪽·특약명만 있고 조항 이름이 없다. 파싱한 쪽 텍스트에서 청크 앞쪽의 가장 가까운 `제N조(...)` 제목을 찾아 붙인다(챗봇 쪽에서 계산, `rag/` 안 고침). 못 찾으면 쪽만 쓴다.

## 7. 대화 상태 (Context Engineering)

- 세션마다 서버 메모리에 `{customer_id?, state, turns[]}`. 매 턴 `state_update`를 합친다.
- LLM에는 전체 대화 대신 **상태 요약 + 최근 3턴 + 이번 턴 근거**만 보낸다(p.69).
- 턴마다 단계별 입출력·비용·지연·cache 토큰을 `chatbot/logs/<세션>.jsonl`에 쓴다(gitignore). 평가와 개선 히스토리의 재료.
- 상담 종료 버튼 → Haiku가 "확인한 내용·안내한 사항·남은 확인"을 요약해 로그에 저장(선택 과제).

## 8. 화면 (웹)

- 백엔드 FastAPI + uvicorn (uvicorn은 설치됨, fastapi는 새로 설치 → `requirements.txt`·lock 갱신). 수업의 hw2에서 쓴 구조와 같다. 프런트는 HTML 한 장 + 바닐라 JS (빌드 도구 없음).
- API: `POST /api/session`(고객 선택 선택) → `POST /api/chat {session_id, message}` → 턴 결과 JSON, `POST /api/session/{id}/end` → 상담 요약.
- 배치:
```
┌ 고객: [선택 안 함 ▾]  상태: 골절 · 입원 · 상해입원특약 ───────────┐
│ 대화                                │ 근거 (이번 턴)                 │
│ 상담사: 골절로 입원했대요...         │ [1] p.123 제3조(보험금 지급사유) │
│ 챗봇: ✅ 답변                        │     원문 ...                    │
│   조건 대조 표 / 결론 [1][2]         │ [2] p.125 ...                  │
│   📞 고객 안내: ...                  │                                │
│ (검색어: 골절로 입원한 경우 ...)      │ 판정: 2/2 · 1.2초 · $0.04      │
│ [입력창                    ] [보내기]│                     [상담 종료]│
└─────────────────────────────────────┴────────────────────────────────┘
```
- 답변 상태별 표시: answered ✅ / need_info ❓(되묻기 문장 강조) / out_of_scope ⛔ / no_evidence ⚠.
- 재작성된 검색어와 의도를 작게 보여 준다(상담사가 챗봇이 질문을 어떻게 이해했는지 확인).

## 9. 평가와 개선

- **멀티턴 평가셋 (내 결정):** 대화 10개 × 3~4턴(약 35턴), `chatbot/eval/conversations.json`. 유형: 후속 질문으로 대상 이어받기(p.69 예시 같은 것), 특약 바꾸기, 정보 부족 → 되묻기, 약관 밖 거절, 면책 조건. 턴마다 `expected_status`, `expected_standalone`(재작성 기대), 근거 문자열(약관에서 찾은 원문)을 적는다. Sonnet으로 초안을 만들고 사람이 검토한다(대회 평가셋 v2와 같은 방식). 대회 질문은 쓰지 않는다.
- **자동 채점:** ① 상태 맞음(answered/need_info/out_of_scope) ② 재작성 품질(Haiku 판정 0·1·2) ③ 검색 Hit@5(대회와 같은 70% 2-gram 규칙, `rag/evaluate.py` 재사용) ④ 인용 정확(인용한 청크에 근거 문자열이 있는가) ⑤ 답변 품질 Rubric 0·1·2(근거 충실·조건 대조·인용, LLM 판정).
- **정성 평가:** 턴별 표(질문·답·판정·사람 메모)를 Claude 아티팩트(또는 엑셀)로. 바꾼 것 하나마다 버전(v1, v2…)으로 점수 비교 → 개선 히스토리. 대회처럼 한 번에 한 가지만 바꾼다.
- 명령: `venv\Scripts\python.exe -m chatbot.eval` → `chatbot/eval/results/vN.json` + 요약 출력.

## 10. 폴더 구조

```
chatbot/
  config.json        검색 설정 경로, 모델, 호출 상한
  app.py             FastAPI, 정적 파일
  pipeline.py        한 턴 8단계 (단계별 함수)
  tools.py           search_policy · get_clause · get_contract, 조항 이름 찾기
  state.py           세션·상태·최근 턴
  llm.py             Anthropic 호출(도구 루프, 구조화 출력, cache 토큰·비용 기록). rag/llm.py와 따로
  prompts/*.md       system, few-shot, 판정 rubric, 요약
  data/contracts.json 가짜 고객 3명
  static/index.html
  eval/ conversations.json, run (python -m chatbot.eval), results/
  logs/ (gitignore)
tests/test_chatbot_*.py   가짜 LLM으로 단계·상태·인용 검증·API 테스트
```

## 11. 구현하는 사람에게 맡기는 것

- 단계별 함수의 세부 시그니처, 프롬프트 문구(원칙은 위대로), 화면 CSS
- 검색 메모리 캐시가 필요한지(실측 후), 도구+구조화 출력을 한 호출로 할지 두 호출로 할지(API 확인 후)
- 한 턴 지연이 20초를 넘으면: effort 낮추기 또는 ②③ 합치기를 평가 Run으로 제안 (사용자 결정)

## 11-1. 검토에서 나온 것 (내 결정)

- `search_policy`의 `rider` 인자: `search()`는 질문 글에서 특약을 찾으므로(`detect_rider`), rider가 오면 검색어 앞에 특약 이름을 붙여 넘긴다. `rag/`는 고치지 않는다.
- 다시 검색(B)은 한 턴에 한 번만. 도구 호출 상한 3회와 따로 센다.
- 지연 목표 20초는 두 PC에서 모두 재고 기록한다. 넘으면 ②③을 한 번의 Haiku 호출로 합치는 것을 첫 개선 후보로 삼는다.

## 12. 끝났다고 볼 기준

- 웹에서 3턴 이상 멀티턴 대화가 되고(후속 질문이 앞 대상을 이어받음), 답변마다 조항·쪽 인용이 붙고, 근거 없으면 되묻기/보류, 약관 밖은 거절
- `README.md`에 실행 방법·구조·모델·프롬프트 위치, 테스트 통과(API 없이)
- 멀티턴 평가 v1 결과와 개선 히스토리(아티팩트 또는 엑셀)
