# semantic-cache-judge

시맨틱 캐시에서 저장된 답을 재사용할지를, 검색된 상위 후보들의 정보로 학습한 판정자가 정하는 실험 코드.
[MVR-Cache](https://github.com/PKU-SDS-lab/MVR-Cache)(ICML 2026)에 붙여 쓰는 플러그인 형태이고, MVR-Cache·vCache 코드는 이 저장소에 없음.

## 배경

- 시맨틱 캐시: 이전과 비슷한 질문이 오면 LLM을 다시 부르지 않고 저장된 답을 돌려주는 방식
- 목표: 틀린 답을 돌려주는 비율(오류율)을 상한 δ 아래로 지키면서 재사용(히트)을 최대한 늘리기
- vCache(ICLR 2026)의 방식: 캐시에 저장된 질문마다 "재사용했다면 맞았는지"를 기록(관측)해 두고, 이 기록으로 재사용 기준을 정함
- vCache의 한계: 관측이 6개 미만인 질문은 무조건 LLM을 호출 → 재사용해도 됐을 요청을 많이 놓침

## 방법

vCache의 재사용 규칙을 아래 세 가지로 대체.

- **판정자**: 상위 10개 후보를 보고, 가장 비슷한 후보(1등)의 답이 맞을 확률을 내는 로지스틱 회귀. 확률이 기준값 p\* 이상이면 재사용. 입력은 네 가지
  - 1등 후보의 유사도
  - 이웃 답 일치율: 1등을 뺀 나머지 후보 중 캐시된 답이 1등과 같은 후보의 비율
  - 후보 수
  - 1등과 2등의 점수 차
- **온라인 재학습**: 5,000요청마다, 그때까지 LLM을 부른 요청에서 1등 후보가 맞았는지를 모아 판정자를 다시 학습. 이때 1등 후보의 관측 수 n을 log(1 + n)으로 바꿔 입력에 추가
- **실행 중 오답 한도**: 재사용 때문에 생길 것으로 예상되는 오답 수가 "0.9δ × 지금까지 요청 수"를 넘지 않게 제한
  - 판정자 확률을 0.02 간격 구간으로 나누고, 구간마다 실제 오답률을 LLM 호출 결과로 계속 추정
  - 한도를 넘길 구간은 재사용을 막음
  - 한도를 통과한 요청 중 10%는 오답률 추정을 위해 일부러 LLM에 보냄

p\* 정하는 법

- 수집용 프롬프트(4,000건, LmArena는 8,004건)를 vCache 규칙으로 미리 돌린 기록 사용
- 판정자 확률은 5-fold 교차 예측으로 계산 (각 행을 그 행이 학습에 들어가지 않은 모델로 예측)
- p\*를 낮출수록 재사용과 오답이 함께 늘어남. "재사용으로 생긴 오답 수 / 전체 요청 수"의 95% 신뢰 상한(Clopper-Pearson)이 δ 이하인 가장 낮은 p\*를 고름
- 수집 시드 42~45 네 번의 값 중 중앙값을 최종 p\*로 씀

## 결과

조건
- 캐시 미스일 때만 새 답을 캐시에 넣는 방식(cache-on-miss), 임베딩 `BAAI/bge-base-en-v1.5`, MVR-Cache 커밋 `8cfaa0b`
- δ = 1%, 요청 순서 5가지로 반복한 평균 ± 표준편차, NVIDIA A40
- Classification·LmArena는 처음 2,000요청을 집계에서 제외

| 데이터셋 (테스트 요청 수) | 히트율 | 오류율 | vCache 대비 (같은 오류율) | B0 대비 (같은 오류율) |
|---|---|---|---|---|
| SemBenchmarkClassification (41,000) | 31.51 ± 0.62% | 0.539% | +16.97 ± 1.21%p | +16.90 ± 0.74%p |
| LmArena (56,048) | 62.60 ± 0.84% | 0.223% | +26.94 ± 1.55%p | +35.81 ± 4.68%p |
| SemBenchmarkSearchQueries (146,000) | 7.26 ± 0.11% | 0.834% | +0.68 ± 0.15%p | +1.17 ± 0.21%p |

- 비교 대상
  - vCache: 원본 그대로
  - B0: 판정자와 같은 검색 방식(MVR-Cache 검색, 프롬프트는 나누지 않음)에 vCache 규칙만 쓴 것. 판정자 자체의 효과를 보기 위한 기준선
- 같은 오류율 비교
  - 판정자와 기준선은 오류율이 서로 달라 히트율을 바로 비교할 수 없음
  - 기준선을 여러 δ로 돌려 (오류율, 히트율) 점을 얻고, 오류율 순으로 직선으로 이음
  - 판정자와 같은 오류율일 때의 기준선 히트율을 이 선에서 읽어 차이를 계산. 반복마다 따로 계산
- 판정자 45실행(데이터셋 3 × δ 0.5·1·2% × 반복 5) 모두 오류율의 95% 상한이 δ 미만
- SearchQueries의 개선 폭이 작은 이유: 가장 가까운 후보가 정답인 경우가 47.9%뿐이라, 재사용을 조금만 늘려도 오답 한도에 닿음
- 판정자 때문에 늘어나는 시간: 요청당 0.6~2.0ms (MVR-Cache 코드를 직접 고친 실험 코드 기준). 이 플러그인은 후보 점수를 한 번 더 계산해서 조금 더 걸림
- 실험은 MVR-Cache 코드를 직접 고쳐서 진행. 이 플러그인과 요청마다 같은 판정을 내리는 것을 확인함(Classification 300요청, vCache·B0·판정자 세 설정)
- LmArena 수집 데이터는 두 가지: 무작위로 뽑은 4,000행, 같은 정답 묶음(ID_Set)을 묶음째 뽑은 4,004행 (합계 8,004행, 다른 데이터셋은 4,000행). 테스트는 수집에 쓴 행을 뺀 56,048행이고, 기준선도 같은 테스트로 비교
- SearchQueries의 초기 판정자는 문장을 구두점에서 최대 8조각으로 나누는 설정으로 수집한 기록에서 학습한 것. 실제로 나뉜 문장은 4,000개 중 19개(0.47%)뿐이고, 나머지는 나누지 않은 경우와 같음
- 세그먼트별 가중치 등 중간에 그만둔 실험의 코드는 제외

## 파일 구성

```text
cache_judge/
  policy.py          JudgePolicy (MVR-Cache의 VerifiedSplitterDecisionPolicy 상속)
  consensus.py       이웃 답 일치율, 판정자, 온라인 재학습
  rule_splitter.py   학습된 모델 없이 구두점에서 나누는 분할기 (실험에서는 나누지 않는 설정으로만 사용)
  plugin.py          원본 평가 스크립트가 이 정책과 분할기를 쓰도록 연결
run_eval.py          원본 평가 스크립트를 플러그인과 함께 실행, 요청별 판정 기록 저장
fit_judge.py         수집 기록으로 판정자 학습, p* 계산
scripts/
  make_splits.py     Hugging Face 데이터에서 실험 때와 같은 수집용·테스트용 파일 생성
  make_order.py      반복 k의 요청 순서 (k = 1은 파일 순서, 나머지는 default_rng(1000 + k)로 섞음)
  run_config.py      설정별 실행: vanilla(vCache) / b0 / judge(판정자) / collect(수집)
  pstar_median.py    시드별 p*의 중앙값
  summarize.py       히트율·오류율 집계, 같은 오류율 비교
```

원본 코드는 고치지 않고 아래 네 지점에만 끼어드는 구조.

| 원본 동작 | 플러그인 동작 |
|---|---|
| 벡터 검색(HNSW)으로 후보 찾기 | 찾은 후보를 원본과 같은 점수 함수(MaxSim)로 다시 점수 매기고, 판정자 입력값 계산 |
| vCache의 재사용 판단 (`_Algorithm.select_action`) | vCache 판단과 관측 기록은 그대로 두고, 최종 결정만 판정자 결과로 교체 |
| LLM 호출 뒤 캐시 갱신 | 1등 후보가 맞았는지 기록해 재학습·오답 한도에 사용 |
| 요청 처리 (`process_request`) | 재학습 주기와 오답 한도 계산을 위해 요청 수를 셈 |

## 설치

```bash
git clone https://github.com/PKU-SDS-lab/MVR-Cache.git
cd MVR-Cache && git checkout 8cfaa0b
# MVR-Cache의 environment/ 안내대로 환경 구성, 저장소에 든 hnswlib 빌드
# (다중 벡터 검색에 knn_query_skipping_duplicates_with_parent 함수 필요)
pip install scikit-learn "scipy<1.17" pandas pyarrow
export MVR_CACHE=$PWD
export PYTHONPATH=$MVR_CACHE/mvr-cache:$MVR_CACHE/rl-training-algorithm
```

vLLM·LangChain은 설치 불필요. 미리 저장된 답으로 돌리는 벤치마크라 실제로 쓰이지 않고, `run_eval.py`가 빈 모듈로 대신함.

## 실행 방법

아래 명령은 모두 이 저장소 폴더에서 실행. `scripts/run_config.py`가 실험 때 인자를 그대로 넣어 `run_eval.py`를 대신 실행해 줌.

`run_eval.py`를 직접 쓸 때
- `$MVR_CACHE/mvr-cache` 폴더에서 실행
- 이 저장소의 옵션(`--splitter-mode`, `--judge-*`, `--budget*`, `--refit-*`, `--collect-features`, `--cache-response-col`)은 플러그인이 받고, 나머지는 원본 스크립트로 넘어감
- 옵션 기본값은 실험 때 값. 단 `--splitter-mode`는 원본처럼 학습된 분할기(`rl`)가 기본이라 `rule`을 직접 지정

1. 데이터 분할: 데이터셋 버전(Hugging Face revision)과 시드 42를 고정해 실험 때와 같은 파일을 만듦

   ```bash
   python scripts/make_splits.py cls --out data/cls   # collect.parquet 4,000행, test.parquet 41,000행
   python scripts/make_splits.py sq --out data/sq     # collect.parquet 4,000행, test.parquet 146,000행
   python scripts/make_splits.py lm --out data/lm     # collect_random 4,000행, collect_block 4,004행, test.parquet 56,048행
   ```

   실행하면 파일마다 지문(행 순서로 계산한 해시)이 출력됨. 테스트 파일이 아래 값이면 실험 때와 같은 파일
   - Classification `f215310197be`, SearchQueries `7802bea6d3e6`, LmArena `1f38e5aad950`

2. 특징 수집: 수집용 파일을 vCache 규칙으로 돌리면서 판정자 입력값과 정답 여부를 기록. 시드 42~45로 한 번씩, δ = 1%

   ```bash
   for s in 42 43 44 45; do
     python scripts/run_config.py --config collect --dataset cls --data data/cls/collect.parquet \
       --delta 0.01 --rep $s --out collect/cls
   done
   ```

   LmArena는 `collect_random`과 `collect_block`을 따로 실행(각각 빈 캐시에서 시작). 결과 파일 이름이 같으므로 `--out`을 `collect/lm_random`, `collect/lm_block`처럼 다르게 지정

3. 판정자 학습과 p\* 계산: 시드마다 학습한 뒤, 판정자는 시드 42 것을 쓰고 p\*는 네 시드 값의 중앙값을 씀

   ```bash
   for s in 42 43 44 45; do
     python fit_judge.py collect/cls/collect_s$s.jsonl --out-dir fits/cls/s$s
   done
   python scripts/pstar_median.py fits/cls/s42 fits/cls/s43 fits/cls/s44 fits/cls/s45 --budget 0.01
   ```

   LmArena는 두 기록을 무작위 → 묶음 순서로 함께 넘김 (합계 8,004행으로 학습)

   ```bash
   python fit_judge.py collect/lm_random/collect_s42.jsonl collect/lm_block/collect_s42.jsonl --out-dir fits/lm/s42
   ```

4. 테스트 실행과 집계

   ```bash
   python scripts/make_order.py data/cls/test.parquet --rep 2 --out orders/cls/order2.parquet
   python scripts/run_config.py --config judge --dataset cls --data orders/cls/order2.parquet \
     --delta 0.01 --rep 2 --judge fits/cls/s42/judge.json --pstar <p*> --out runs/cls/rep2
   python scripts/run_config.py --config vanilla --dataset cls ...   # 같은 오류율 비교를 위해 기준선은 여러 δ로 실행
   python scripts/summarize.py runs/cls/rep2/*.jsonl --skip 2000 --curve vanilla
   ```

   - `--curve`: 비교할 기준선. vCache와 비교하려면 `vanilla`, B0와 비교하려면 `b0`
   - `--skip`: 집계에서 뺄 앞쪽 요청 수. Classification·LmArena는 2000, SearchQueries는 0(전체 집계)

## 라이선스

MIT. 단, MVR-Cache와 vCache는 원저자들이 CC BY-NC-ND 3.0으로 배포하므로 MVR-Cache 저장소에서 따로 받아야 함.
