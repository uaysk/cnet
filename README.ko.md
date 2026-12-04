# CNET · Tesla P40 네트워크·리소스 예측

CNET은 Mamba-3 상태를 이어 쓰며 네트워크 트래픽, 리소스 사용량, Cilium 드롭을 예측합니다. Pascal 호환 구현과 합성 데이터로 학습·예측·보정·평가하는 예제를 제공합니다.

## 주요 시사점

- 기존 P40 비교에서 CUDA Graph를 적용한 FP32 요청의 중앙 지연은 **2.72ms에서 0.840ms**로 줄었습니다.
- 관측 시각, 실제 가용 시각, 예측 발행 시각을 구분합니다. 차트는 5분·15분 예측을 타깃 구간 종료 시각에 놓고 실제값과 같은 시점에서 비교합니다.
- 공개 예제는 합성 입력으로 채택 모델의 공통 구조를 학습·검증합니다. 실제 운영 결합 모델을 재구성하려면 비공개 관측과 전문가 모델의 학습 결과물이 필요합니다.

## 공통 개발 평가의 예측 오차

채택한 CNET 모델과 비 ML 방법 19종을 같은 공통 개발 평가에서 비교했습니다. 전체 평가 범위는 개체 70개, 타깃 13개, 예측 원점 690개, 유효 셀 388,671개입니다. 각 행의 비 ML 값은 해당 지표에서 평가 가능한 방법 중 가장 낮은 오차입니다. 오차는 낮을수록 좋으며 차이는 `100 × (ML / 비 ML − 1)`입니다. nMAE는 정규화 평균 절대 오차이고, Q90 초과량은 실측이 Q90을 넘어선 크기를 정규화한 값입니다. 독립 평가는 미확정입니다. [채점 구현](cnet/scoring.py)

| ID | 오차 지표 | CNET ML | 최우수 비 ML | 비 ML 방법 | ML 오차 차이 |
| --- | --- | ---: | ---: | --- | ---: |
| M01 | 에이전트 CPU nMAE | 0.01660167 | 0.01820161 | `historical-residual-selection` | -8.79% |
| M02 | 에이전트 메모리(WSS) nMAE | 0.01526505 | 0.01546493 | `markov-state-residual` | -1.29% |
| M03 | 에이전트 CPU Q90 핀볼 손실 | 0.00645234 | 0.00661485 | `historical-residual-selection` | -2.46% |
| M04 | 에이전트 메모리 Q90 핀볼 손실 | 0.00406551 | 0.00442678 | `ewma10` | -8.16% |
| M05 | 에이전트 CPU Q90 정규화 초과량 | 0.00280926 | 0.00079660 | `seasonal-naive-24h` | +252.66% |
| M06 | 에이전트 메모리 Q90 정규화 초과량 | 0.00127618 | 0.00216386 | `last-value` | -41.02% |
| M07 | 노드 트래픽 nMAE | 0.24623202 | 0.30349551 | `historical-residual-selection` | -18.87% |
| M08 | 워크로드 트래픽 nMAE | 0.07193613 | 0.07357446 | `historical-residual-selection` | -2.23% |
| M09 | 피크 트래픽 nMAE | 0.53496949 | 0.60234043 | `ewma40` | -11.18% |
| M10 | 워크로드 CPU·메모리 nMAE | 0.03336157 | 0.03807035 | `ewma40` | -12.37% |
| M11 | Cilium 드롭 nMAE | 0.29315249 | 0.29321409 | `rolling-quantile-60m` | -0.02% |
| M12 | Cilium 드롭 Q90 핀볼 손실 | 0.15104670 | 0.15977924 | `markov-state-residual` | -5.47% |

## 작업과 결과 화면

[![실측 및 Q50–Q90 밴드를 표시한 실제 CNET 예측 차트](docs/images/cnet-forecast.png)](docs/images/cnet-forecast.png)

*실시간 예측 탭의 5분 송신·수신 대역폭입니다. 실측이 들어온 구간에는 실제값을 보정 Q90 및 Q50–Q90 밴드와 함께 표시합니다.*

[![CNET 예측 오차 히트맵과 동일 표본 모델 비교](docs/images/cnet-accuracy-6h.png)](docs/images/cnet-accuracy-6h.png)

*12월 3일 19:30부터 4일 01:30까지 6시간(KST)을 표시했습니다. 15분 히트맵의 96칸 모두에 실측과 예측이 짝지어진 표본이 있으며, 모델별 오차는 동일 표본으로 비교합니다.*

[![Cilium 제어 탭의 리소스 요청과 서비스 속도 권장값](docs/images/cnet-cilium-control.png)](docs/images/cnet-cilium-control.png)

*Cilium 제어 탭에 관측된 CPU·메모리 요청과 한도, 서비스 수신·송신 제한, ML 권장값을 표시했습니다. 운영 식별자는 치환했습니다.*

[![실제 CNET 대시보드의 추론 흐름](docs/images/cnet-inference-flow.png)](docs/images/cnet-inference-flow.png)

*실제 대시보드에서 수집, 병렬 모델·전문가 경로, 결합·보정과 발행을 보여주는 그래프입니다.*

[![하이퍼파라미터 축 전체와 trial 16개를 표시한 Katib 실험 상세 화면](docs/images/katib-experiment-details-full.png)](docs/images/katib-experiment-details-full.png)

*실제 Katib UI에 완료된 trial 16개를 Objective부터 Traffic current load weight까지 12개 축으로 표시했습니다. 수치 축에 관측 범위 기준 여백을 뒀으며 실험과 trial 식별자는 치환했습니다.*

## 로컬 재현

Linux x86-64와 CPython 3.13에서 검증한 환경을 사용합니다.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r locks/cpu-py313-linux-x86_64.txt
.venv/bin/python -B -m cnet smoke runs/smoke --epochs 2
.venv/bin/python -B -m cnet review runs/smoke/evaluation.json
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m cnet serve runs/smoke
```

[로컬 예측 화면](http://127.0.0.1:8080)에서 Q50·보정 Q90·성숙 실측·비 ML 값을 비교할 수 있습니다. [구조](docs/design.md), [실험과 한계](docs/experiments.md), [검증 명령](docs/reproduce.md), [공개 범위](docs/release.md), [라이선스 검토](docs/licenses.md)를 참고하세요. [English README](README.md)

## 라이선스

CNET이 작성한 코드와 문서는 [Apache-2.0](LICENSE)을 따릅니다. 업스트림 출처는 [NOTICE](NOTICE)에 표시했습니다.
