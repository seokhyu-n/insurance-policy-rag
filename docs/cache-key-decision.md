# 결정 대기: 임베딩 캐시 키 (2026-11-30 집 PC)

학원 PC에서 새 세션을 열면 이 문서를 보고 **유지할지, 원래대로 되돌릴지** 사용자와 정한다.

## 무엇이 문제였나

- 청크 682개를 임베딩하는 데 1분쯤 걸린다. 그래서 결과를 `cache/emb/*.npy`에 저장해 두고 다음 실행 때 다시 쓴다.
- 저장 파일 이름(캐시 키)에는 원래 **모델 이름 + 청크 내용**만 들어 있었다.
- 그래서 환경이 바뀌어도 예전 파일을 그대로 썼다. 예를 들어 torch를 GPU(CUDA) 버전으로 바꾸거나 패키지를 업데이트해도 예전 CPU 결과를 읽는다. 환경이 바뀌면 임베딩 값이 아주 조금 달라질 수 있다.
- 최종 검토 수정 때 README·HISTORY·커밋 13c53ec에는 "키에 패키지 버전·장치가 들어 있다"고 적었다. 하지만 실제 코드에는 상수(`PREFIX_RULE_VERSION`)만 추가돼 있었다. 문서와 코드가 달랐다.

## 집 PC에서 한 수정

- `rag/embed.py`
  - `env_tag()`를 추가했다. sentence-transformers 버전, torch 버전, 장치(cpu/cuda), 접두어 규칙 버전을 문자열로 돌려준다. 이 PC의 값은 `st6.3.0-torch2.15.0+cpu-cpu-prefix1`이다.
  - `cache_path(model, texts)`를 추가했다. 캐시 키는 모델 이름 + `env_tag()` + 청크 내용이다.
  - `embed_passages`가 `cache_path`를 쓴다.
- `tests/test_embed_cache.py`: 테스트 4개를 추가했고 모두 통과했다. 같은 입력이면 같은 파일, 환경·모델·텍스트가 다르면 다른 파일, env_tag 형식을 확인한다.
- 이 수정으로 README의 설명이 사실이 된다. 문서는 고치지 않았다.
- **집 PC 확인 완료:** 전체 테스트 47개 통과. run01을 임시 폴더에 다시 만든 submission.json이 기존 `runs/run01/submission.json`과 바이트 단위로 같다. 캐시 키가 바뀌어서 첫 실행은 임베딩을 새로 계산한다(1분 정도).

## 학원 PC에서 정할 것

먼저 확인할 것:

```powershell
$env:PYTHONUTF8=1
venv\Scripts\python.exe -m pytest
venv\Scripts\python.exe -m rag.run configs/run01.json --out-root $env:TEMP\r01chk
fc.exe /b runs\run01\submission.json $env:TEMP\r01chk\run01\submission.json
```

- 테스트가 모두 통과하고 두 submission.json이 같으면 수정은 안전하다.

그다음 선택:

| 선택 | 언제 | 할 일 |
|---|---|---|
| **유지 (추천)** | GPU(CUDA torch)를 쓸 가능성이 있거나 PC 두 대의 패키지 버전이 다를 수 있을 때 | 그대로 둔다 |
| **원래대로** | 두 PC 모두 CPU만 쓰고 환경을 바꿀 일이 없을 때 | `rag/embed.py`를 수정 전으로 되돌리고 `tests/test_embed_cache.py`를 지운다. README의 "키에 sentence-transformers·torch 버전, 장치…" 문장과 HISTORY의 해당 줄을 "키는 모델 이름과 청크 내용뿐, 환경을 바꾸면 `cache/` 폴더를 지울 것"으로 고친다 |

어느 쪽이든 정하면 이 문서를 지우거나 "결정: …"을 적고, `docs/HISTORY.md`에 한 줄 남긴다.
