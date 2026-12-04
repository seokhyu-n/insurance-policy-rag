# 보험 약관 RAG 검색 대회 + 상담사용 멀티턴 챗봇

부트캠프 2주차 과제 코드입니다.

1. **RAG 검색 대회**: 보험 약관 PDF(신한우리아이치아보험 PlusⅢ, 294쪽)에서 질문마다 근거 문단 5개를 찾아 `submission.json`으로 냅니다. 점수는 MRR@5(첫 정답이 몇 번째에 나오는지)입니다.
2. **추가 과제 – 상담사용 멀티턴 RAG 챗봇**: 콜센터 상담사가 통화 중에 쓰는 웹 챗봇입니다. 약관 근거(조항·쪽)를 붙여 답하고, 앞 대화를 이어받아 "그럼 두 개면요?" 같은 후속 질문을 이해합니다. 근거가 없으면 답하지 않고, 무엇을 묻는지 모르면 되묻고, 약관 밖 질문은 거절합니다.

> 이 저장소에는 **대회 자료(약관 PDF, 대회 질문)와 약관 원문을 길게 담은 파일을 넣지 않았습니다.** 대회 안내의 "대회 원본 데이터는 올리지 않는다"를 따르기 위해서입니다. 아래 "직접 실행하려면"을 보세요.

## 대회 최종 점수

| 구조 | 리더보드 MRR@5 | Hit@1 | Hit@5 |
|---|---|---|---|
| **run20p** (Opus 구조, 공식 점수) | **0.9733** | 0.964 | 0.984 |
| run26bp (무료 구조) | 0.8911 | 0.828 | 0.976 |

- **run20p**: 하이브리드 검색 + bge 리랭커 위에 Claude Opus 5.5가 상위 10개의 순서를 다시 매기고(순서를 바꿔 두 번 물어 합침), 바꾼 검색어·원래 질문·HyDE로 후보를 넓힌 구조입니다. 리더보드는 이름별 최고 점수를 보여 주므로 이것이 공식 점수입니다.
- **run26bp**: Opus 없이 API 비용 0으로 만든 구조입니다(조항 단위 청킹 + 바꾼 검색어·원래 질문·HyDE 검색 + bge 리랭커 + 문단 정리, 저장해 둔 Haiku 결과를 다시 써서 실행할 때 API를 부르지 않음). 상담 챗봇은 이 무료 구조의 검색(run26a)을 씁니다.

## 검색 구조 (대회)

```
약관 PDF ─ 파싱(pymupdf4llm) ─ 청킹 ─ 하이브리드 검색 ─ 리랭커 ─ (Opus 리랭킹) ─ 문단 정리 → Top-5
                              │        BM25 + 벡터(KURE-v1)   bge-reranker-v2-m3
                              └ 조각마다 특약 이름을 머리말로 붙임, 질문이 특약을 지정하면 그 특약 안에서만 검색
```

- **파싱**: `pymupdf4llm`으로 쪽마다 마크다운으로 바꿉니다 (`rag/parse.py`). Docling·MarkItDown과 비교해 유지했습니다.
- **청킹**: 500자/200자 겹침 또는 조항 단위(제N조 경계, 겹침 없음) (`rag/chunk.py`).
- **1차 검색**: 형태소(kiwipiepy) BM25 + 임베딩(`nlpai-lab/KURE-v1`)을 RRF로 합칩니다 (`rag/retrieve.py`). 질문은 Claude Haiku 5.5가 약관 용어로 바꾼 검색어로 검색하고, 원래 질문과 HyDE(Haiku가 지은 가상 약관 문장)로도 후보를 더합니다 (`rag/rewrite.py`, `rag/hyde.py`).
- **리랭커**: `BAAI/bge-reranker-v2-m3`가 후보를 다시 채점합니다.
- **Opus 리랭킹(선택)**: bge 상위 10개를 Claude Opus 5.5가 다시 순서 매기고, 순서를 거꾸로 해 한 번 더 물어 두 순위를 합칩니다 (`rag/llm_rerank.py`). API 비용이 드는 단계라, 쓰지 않는 "무료 구조"도 따로 비교했습니다.
- **문단 정리**: 순위는 그대로 두고 제출 문단의 마크다운 기호·HTML 태그를 빼고 남는 자리를 약관 원문 뒤 글로 채웁니다 (`rag/passage.py`).
- Run마다 설정 파일 하나(`configs/runNN.json`)로 실행합니다. 한 Run에서는 한 가지만 바꿨습니다.

## Run 기록 요약 (리더보드 MRR@5)

| 단계 | 바꾼 것 | 리더보드 |
|---|---|---|
| 공식 Baseline | 대회 제공 기준선 | 0.5321 |
| run06a | 하이브리드 검색 + bge 리랭커 + 특약 머리말·필터 + 청킹 겹침 200자 (첫 제출) | 0.8303 |
| run07a | Haiku로 질문을 약관 용어 검색어로 바꾸기 | 0.8583 |
| run11c | 임베딩 e5-small → KURE-v1 | 0.8615 |
| run12a | Opus 5.5 리랭킹 | 0.9541 |
| run14a | 원래 질문으로도 1차 검색(Multi-query) | 0.9633 |
| run17a | Opus에게 순서를 바꿔 두 번 묻기 | 0.9653 |
| run18a | 제출 문단 정리·채우기 | 0.9713 |
| run20p | HyDE 검색 추가 | 0.9733 |
| run26bp (무료 구조) | Opus 없이: 조항 단위 청킹 + 원래 질문·HyDE 검색 + 문단 정리 | 0.8911 |

전체 표(자체 평가 점수, 채택하지 않은 시도와 이유 포함)는 `docs/RUNS.md`, 날짜별 기록은 `docs/HISTORY.md`에 있습니다.

## 상담 챗봇 (`chatbot/`)

한 턴을 강의자료의 8단계로 처리합니다 (`chatbot/pipeline.py`).

| 단계 | 하는 일 | 모델 |
|---|---|---|
| ① 질문 입력 | 대화 상태 요약 + 최근 3턴 + (선택) 가상 고객 계약 | – |
| ② 질의 재작성 | 앞 대화를 반영해 혼자 읽히는 검색 질문으로 | Haiku 5.5 |
| ③ 의도 분류 | 보장여부·지급조건·면책·절차·약관외. 약관 밖이면 거절, 무엇을 묻는지 모르면 되묻기 | Haiku 5.5 |
| ④ 약관 검색 | 답변 모델이 검색 도구(`search_policy`·`get_clause`·`get_contract`)를 고르고 앱이 실행 | Sonnet 5.5 |
| ⑤ 근거 판정 | 찾은 근거로 답할 수 있는지 0·1·2점 | Haiku 5.5 |
| ⑥ 답변 생성 | 지급 조건을 하나씩 대조한 뒤 결론, 조항·쪽 인용 | Sonnet 5.5 |
| ⑦ 구조화 출력 | 상태·조건 대조·답변·인용·되묻기·고객 안내 멘트를 JSON Schema로 고정, 검색하지 않은 조항 인용은 코드가 뺌 | – |
| ⑧ 화면 | 대화 + 근거 원문(답변이 인용한 곳 강조), 인용 번호를 누르면 근거로 이동. 기다리는 동안 단계 진행 표시, 상담 종료 때 상담 이력 요약 | – |

- 검색은 대회 검색 시스템을 그대로 씁니다. 설정은 `chatbot/config.json`의 `base_config` 경로로 고릅니다(지금은 `configs/run26a.json`, Opus 없음).
- 프롬프트는 `chatbot/prompts/*.md`입니다.

1주차 기법을 쓴 곳:

| 1주차 기법 | 이 챗봇에서 |
|---|---|
| System·User Prompt 분리 | 상담 원칙·금지는 system(`prompts/*.md`), 대화 상태·근거·질문은 user |
| Markdown 프롬프트 템플릿 | system은 `# 역할 · # 원칙 · # 금지 · # 예시 · # Output format`, user는 `# 대화 상태 · # 최근 대화 · # 근거 · # 질문` |
| Few-shot | 의도 분류 경계 사례, 재작성 예시, 좋은 답·되묻기·근거 없음·거절 예시 |
| Decomposition · Chaining | 재작성 → 분류 → 검색 → 판정 → 답변을 단계 함수로 연결 |
| CoT | 답변 JSON의 `conditions`에 지급 조건을 하나씩 yes/no/unknown으로 대조한 뒤 결론 |
| Rubric | 근거 충분성 0·1·2, 평가 때 재작성·답변 품질 0·1·2 자동 채점 |
| 정보 부족 처리 | 무엇을 묻는지 모르면 되묻기, 근거가 없으면 "근거 없음" |
| Structured Outputs | 모든 LLM 단계가 JSON Schema 출력 |
| Function calling | `search_policy` · `get_clause` · `get_contract` (strict 도구, 앱이 실행, 턴당 3번) |
| Context Engineering | 전체 대화 대신 상태 요약 + 최근 3턴 + 이번 턴 근거만, 질문은 맨 끝 |
| Prefix cache | 고정 system 프롬프트에 `cache_control`. 단계별 cache 토큰을 기록해 화면에 적중 비율 표시. 측정(평가 대화 3턴): 2턴부터 모든 단계가 캐시를 읽어 적중 35~48%, 턴 비용 18~25% 절감 |
| 평가·개선 | 멀티턴 평가셋으로 v1 → v2 → v3 개선 |

선택 기법 (2주차 추가 과제 "도전할 기법들"): 답변 내용(프롬프트·검색 설정)은 바꾸지 않고 더한 것입니다.

| 기법 | 하는 일 |
|---|---|
| 상담 이력 자동 요약 | 상담 종료 버튼 → 확인한 내용·안내한 사항·남은 확인 사항을 Haiku 5.5가 JSON Schema로 요약(`chatbot/summary.py`). 대화에서 인용한 조항에 번호를 붙여 모델은 번호만 고르게 해, 요약의 조항·쪽 인용은 모두 실제 대화에서 인용한 것 |
| Prefix cache 측정 | 단계별 cache 읽기/쓰기/전체 입력 토큰 기록(`python -m chatbot.eval.cache_measure`). Haiku·Sonnet 5.5의 캐시 최소 길이(512토큰)를 먼저 확인했고, 실측에서 모든 단계가 캐시됨. 결과 표는 `chatbot/eval/HISTORY.md` |
| 근거 하이라이트 | 근거 원문에서 답변 인용과 겹치는 곳을 LLM 없이 코드로 찾아 강조(`chatbot/highlight.py`): 그대로 찾기 → 표 칸 조각 → 2-gram이 많이 겹치는 문장 |
| 단계 진행 표시 | 기다리는 동안 재작성 → 분류 → 검색(검색어) → 판정 → 답변 작성을 실시간 표시(`POST /api/chat/stream`, Server-Sent Events). 답변 글자 스트리밍 대신 고른 방식 |

- **평가**: 멀티턴 평가 대화 11개·41턴(`chatbot/eval/conversations.json`)으로 버전마다 채점했습니다. v1 → v3에서 상태 정확도 0.732 → 0.951, 정답 조항 찾기(Hit@5) 0.833 → 0.917, 한 턴 평균 22.2초. 버전별 점수와 바꾼 이유는 `chatbot/eval/HISTORY.md`, 턴별 정성 평가 요약은 아티팩트 "상담 챗봇 평가 요약"(https://claude.ai/artifact/NRs3jtSQwbLQz7kpLh2Tes)에 있습니다.

## 넣지 않은 것과 이유

| 넣지 않은 것 | 이유 | 없을 때 |
|---|---|---|
| `policy.pdf`, `submission_template.json` | 대회 자료 | 아래처럼 대회 사이트에서 받습니다 |
| `data/` (Haiku가 바꾼 검색어, HyDE 문장, Opus 리랭킹 결과 저장본) | 대회 질문이 그대로 들어 있음 | 처음 실행할 때 API로 다시 만듭니다(아래 비용) |
| `baseline_pages.json` (약관 파싱 결과), `runs/` (제출 파일) | 약관 원문·대회 질문이 들어 있음 | 파싱은 처음 실행 때 PDF에서 다시 합니다 |
| `evalset/eval_set_*.json`, `evalset/review_v1*.md` (자체 평가셋) | 정답 근거로 약관 원문을 길게 인용함 | `--eval` 자체 평가는 돌릴 수 없습니다. 평가셋을 만든 코드(`evalset/*.py`)는 있습니다 |
| `chatbot/eval/results/*.json` (챗봇 평가 결과) | 답변 속에 약관 원문 인용이 많음 | 점수는 `chatbot/eval/HISTORY.md` 표에 있습니다 |
| `chatbot/eval/report/` (정성 평가 페이지 원본) | 페이지 데이터가 위 평가 결과에서 만들어짐 | 정성 평가는 아티팩트로 봅니다: https://claude.ai/artifact/NRs3jtSQwbLQz7kpLh2Tes |

## 직접 실행하려면 (Windows, Python 3.12)

```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements-lock.txt
copy .env.example .env      # .env에 자기 ANTHROPIC_API_KEY를 넣는다 (커밋 금지)
$env:PYTHONUTF8=1
```

대회 자료를 저장소 맨 위 폴더에 받습니다 (https://rag-contest.asmr-cove.workers.dev/files/ ).

```powershell
curl.exe -L -o policy.pdf https://rag-contest.asmr-cove.workers.dev/files/policy.pdf
curl.exe -L -o submission_template.json https://rag-contest.asmr-cove.workers.dev/files/submission_template.json
```

대회 Run (예: 무료 구조 run26b → 문단 정리):

```powershell
venv\Scripts\python.exe -m rag.run configs/run26b.json
venv\Scripts\python.exe -m rag.passage configs/run26b.json runs/run26b/retrieval.json runs/run26bp
```

- `data/`가 없으므로 처음 실행할 때 Haiku 검색어·HyDE를 API로 새로 만듭니다(250문항, 약 $0.1 미만으로 추정). Opus 리랭킹이 들어간 Run(run12~run20)은 Opus 호출 비용이 더 듭니다(run20 구조 약 $7~10로 추정). LLM 답은 매번 조금 다를 수 있어 리더보드 점수가 똑같이 나온다는 보장은 없습니다.
- GPU가 6GB 이하면 `$env:RAG_EMBED_DEVICE="cpu"`(임베딩은 CPU, 리랭커만 GPU). 처음 실행 때 KURE 임베딩 모델(약 2.2GB)을 내려받습니다.

상담 챗봇:

```powershell
venv\Scripts\python.exe -m uvicorn chatbot.app:app --port 8000
```

브라우저로 http://127.0.0.1:8000 을 엽니다(서버를 켤 때 검색 모델을 불러오느라 1~2분). 한 턴 약 20~30초, 약 $0.04가 듭니다. 챗봇 평가는 `venv\Scripts\python.exe -m chatbot.eval --version vN --note "바꾼 것"` (41턴, 약 $1.5).

테스트(가짜 LLM, API 비용 없음): `venv\Scripts\python.exe -m pytest`

## 폴더

```
rag/       파싱·청킹·임베딩·검색·리랭킹·문단 정리·자체 채점
configs/   Run 설정 (runNN.json)
chatbot/   상담 챗봇 (app, pipeline, prompts, eval)
evalset/   자체 평가셋을 만든 코드
tools/     비교·진단 도구, 공개용 내보내기
tests/     pytest
docs/      진행 상태(STATE), 날짜별 기록(HISTORY), Run 기록 표(RUNS), 설계·계획(superpowers/)
```
