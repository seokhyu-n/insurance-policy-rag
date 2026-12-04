# run11 설계: 임베딩 모델 비교 (multilingual-e5-small vs e5-large vs bge-m3 vs KURE-v1)

2026-12-01. 짧은 설계 (작은 변경).

## 왜
- 파이프라인 단계 중 임베딩만 한 번도 비교하지 않았다(첫날부터 multilingual-e5-small, 118M·384차원).
- 강의(2주차 p.28): "MTEB 리더보드로 후보를 좁히고, 우리 데이터 평가로 결정한다". 자주 쓰는 예시로 OpenAI text-embedding-3, BGE-M3, multilingual-e5.
- 남은 실패 v38은 후보 20개에 정답이 없음(not_in_candidates) → 1차 검색(BM25 + 임베딩) 문제.

## 목표 / 하지 않을 것
- 목표: run08b에서 임베딩 모델만 바꿔 비교하고 사용자가 채택을 정한다.
- 하지 않음: OpenAI API 임베딩(키 없음·유료), BGE-M3의 sparse·ColBERT 출력(Sparse+Dense는 다음 후보), 후보 수·RRF 변경.

## 후보 (모두 로컬, MIT, 1024차원)
| Run | 모델 | 특징 | 접두어 |
|---|---|---|---|
| run08b (지금) | intfloat/multilingual-e5-small | 118M, 384차원, 512토큰 | query:/passage: |
| run11a | intfloat/multilingual-e5-large | 같은 계열 큰 모델(xlm-roberta-large) → "크기만 키우면?" | query:/passage: (지금 코드가 e5 이름을 보고 자동으로 붙임) |
| run11b | BAAI/bge-m3 | 강의 예시, 다국어 | 없음 (모델 카드: 지시문 필요 없음) |
| run11c | nlpai-lab/KURE-v1 | bge-m3를 한국어 검색 데이터 약 200만 개로 추가 학습 | 없음 |

KURE-v1 모델 카드의 한국어 검색 벤치마크(자체 보고): Recall@10 KURE 0.797 / bge-m3 0.792 / e5-large 0.759.

## 방법
- 설정의 `embedder`만 바꾼다. 코드 변경 없음(SentenceTransformer, 정규화, 캐시 키에 모델 이름 포함).
- 임베딩 효과는 하이브리드의 벡터 쪽에만 들어가고 리랭커가 다시 순위를 매기므로 최종 점수 차이가 작을 수 있다. 그래서 **진단용으로 벡터 검색만의 점수**(`retriever.method: vector`, Top-5)와 **1차 검색 후보 20개 안에 정답이 든 비율**도 같이 잰다(채택 판단은 최종 점수 기준).
- `runs/run11/compare.md`: 최종 점수 표, 벡터만 점수, 후보 안 비율, 유형별, 개선·악화 문항, 대회 질문 1위 바뀐 수, 임베딩 시간·GPU 메모리.
- 결과를 설명하고 사용자가 채택·리더보드 제출을 정한다.

## 고른 것 (Claude 판단, 고칠 수 있음)
- 후보 3개: 같은 계열 크기 효과(e5-large), 강의 예시(bge-m3), 한국어 특화(KURE). 
- 진단용 벡터만 점수·후보 안 비율 추가.

## 만드는 사람에게 남긴 것
- 진단용 벡터만 Run은 제출용이 아니므로 `runs/run11/`에 결과만 두고 Run 표에는 메모로 적는다.
