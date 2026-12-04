# run10 설계: 리랭커 비교 (bge-reranker-v2-m3 vs ko-reranker vs Qwen3-Reranker-0.6B)

2026-12-01. 짧은 설계 (작은 변경).

## 왜
- 지금 가장 약한 곳은 상황적용(MRR@5 0.725)·일상표현(0.864). Hit@5 0.979로 정답은 후보에 거의 들어오는데 1위로 못 올라옴 → 순위를 정하는 리랭커가 맡은 부분.
- 강의(2주차 p.39)가 한국어 리랭커 선택지로 bge-reranker-v2-m3(지금), Dongjin-kr/ko-reranker, Qwen3-Reranker-0.6B, mmarco(run03a에서 탈락)를 든다.

## 목표 / 하지 않을 것
- 목표: run08b에서 리랭커 모델만 바꿔 비교하고, 사용자가 채택을 정한다.
- 하지 않음: 후보 수(20) 변경, Qwen 지시문(instruction) 바꾸기, 4B·8B 모델(8GB GPU에 빠듯), 리랭커 둘 섞기. 필요하면 다음 Run.

## 방법
- run10a = run08b + `Dongjin-kr/ko-reranker` (bge-reranker-large를 한국어로 추가 학습, 560M, max 512, MIT).
- run10b = run08b + `Qwen/Qwen3-Reranker-0.6B` (2025 다국어, apache-2.0). 모델 카드에 sentence-transformers `CrossEncoder("Qwen/Qwen3-Reranker-0.6B")` 사용법이 있어 지금 코드(`rag/retrieve.py`의 CrossEncoder)를 그대로 쓴다. 지시문은 모델 기본값.
- 두 모델이 지금 코드로 제대로 점수를 내는지 먼저 작은 확인(질문 1개, 맞는 문단 vs 엉뚱한 문단 점수 비교)을 하고 Run을 돌린다. 안 되면(예: Qwen 형식 문제) 모델 카드의 다른 사용법으로 바꾸고 그 사실을 기록한다.
- 나머지(파서·청킹·특약 머리말·필터·하이브리드 후보 20·질문 다시 쓰기)는 run08b와 같다. 평가셋 v2, 집 PC GPU.
- `runs/run10/compare.md`: 점수 표, 유형별(특히 상황적용·일상표현), 개선·악화 문항, 대회 질문 1위가 바뀐 수, 검색 시간(문항당)·GPU 메모리.
- 결과를 설명하고 사용자가 채택·리더보드 제출을 정한다.

## 고른 것 (Claude 판단, 고칠 수 있음)
- 후보 두 개는 강의 목록에서 아직 안 해 본 것. 지시문은 기본값(한 번에 한 가지만 바꾸기).
- 1위가 바뀐 대회 질문 수를 함께 봐서 리더보드 제출 가치를 판단.

## 만드는 사람에게 남긴 것
- sentence-transformers 6.3.0이 Qwen3 리랭커의 프롬프트 형식을 자동으로 붙이는지(확인 안 함 → 작은 확인으로 판단).
