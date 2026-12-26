# CNET · Tesla P40 네트워크·리소스 예측

[English](README.md)

CNET은 Mamba-3 상태를 이어 쓰며 네트워크 트래픽, 리소스 사용량, Cilium 드롭을 예측합니다. Pascal 호환 구현과 합성 데이터로 학습·예측·보정·평가하는 예제를 제공합니다.

## 현재 운영 모델

2026년 12월 27일 06시 53분 KST부터 전체 이력으로 재학습한 Mamba-3 모델이 예측을 발행합니다. 첫 발행에서 대시보드의 569개 시계열 모두 중앙값과 보정 Q90이 수신 확인된 예측값과 일치했습니다. 실시간 정확도에는 같은 릴리스의 예측만 집계합니다. [운영 검증 방법](docs/verification.md#serving-checks)

## 2026년 12월 검증 결과

Mamba-3를 각 검증 시작 전의 적격 과거 전체로 다시 학습했습니다. 연속된 세 구간의 6,385,314개 유효 셀에서 **12개 고정 상한 중 5개**를 충족했습니다. 당시 운영 발행값 대비 Q50 정규화 평균 절대 오차는 **56.02%**, Q90 핀볼 손실은 **63.54%** 줄었습니다. 직전 후보도 같은 적격 과거 전체를 사용해 재학습 전후의 예측값은 일치했습니다.

| 검증 구간 | 가중 손실 J ↓ | 상한 충족 |
| --- | ---: | ---: |
| 12월 17~20일 | 1.475435 | 7/12 |
| 12월 20~23일 | 1.388305 | 6/12 |
| 12월 23~26일 | 1.591567 | 1/12 |
| **9일 평균** | **1.485102** | **5/12** |

메모리 최댓값과 피크 트래픽에서 격차가 가장 컸습니다. 결합 모델의 CPU·메모리 Q90 포함률은 다섯 검증 구간 모두 기준을 충족했습니다. 개발 중 반복 사용한 과거 구간이므로 미사용 미래 구간의 성능은 아직 확인되지 않았습니다. [12개 지표와 불확실성](docs/validation.md) · [집계 CSV](docs/validation.csv) · [모델 구조](docs/design.md)

## 이전 비 ML 비교 실험

[![Mamba-3, TSMixer, 전문가 모델의 병렬 구조와 노드·워크로드 트래픽 예측 오차](docs/images/cnet-key-findings-model-ko.png)](docs/images/cnet-key-findings-model-ko.png)

이전 비교 모델은 상태를 유지하는 Mamba-3의 세 분기에 TSMixer와 전문가 모델을 결합해 타깃별 Q50과 보정 Q90을 예측했습니다. 공통 개발 평가에서 표시된 비 ML 방법 13종과 비교했을 때 CNET은 12개 중 11개 지표에서 최저 오차를 기록했습니다. [모델 구조](docs/design.md) · [평가와 런타임 측정](docs/experiments.md)

## 공통 개발 평가의 예측 오차

공통 개발 평가의 전체 범위는 개체 70개, 타깃 13개, 예측 원점 690개, 유효 셀 388,671개입니다. 이미지에는 CNET과 선택한 비 ML 방법 13종의 점수를 표시했습니다. 청록색은 지표별 최저 오차, 보라색 테두리는 최우수 비 ML 방식입니다. 마지막 열은 그 비 ML 점수를 기준으로 계산한 상대·절대 오차 차이이며 음수는 CNET 오차가 더 낮다는 뜻입니다. 대시는 해당 방법의 점수가 산출되지 않은 지표입니다. 독립 평가는 미확정입니다. [채점 구현](cnet/scoring.py)

[![CNET과 비 ML 방법 13종의 지표별 오차, 최우수 방식, CNET의 상대·절대 오차 차이](docs/images/cnet-forecast-error-matrix-ko.png)](docs/images/cnet-forecast-error-matrix-ko.png)

## MLOps

Prometheus와 Netdata에서 수집한 관측을 시간순으로 정렬해 KServe의 운영 모델에 전달합니다. 대시보드는 예측과 실측을 짝지어 오차를 계산하고 서빙 상태와 데이터 품질을 추적합니다.

[![CNET의 관측 수집·KServe 예측·모니터링과 Kubeflow 후보 학습·보호 평가·Registry 등록을 잇는 MLOps 라이프사이클](docs/images/cnet-mlops-lifecycle-ko.png)](docs/images/cnet-mlops-lifecycle-ko.png)

Kubeflow Pipelines는 가용 조건을 충족한 실측을 시간순으로 분리해 학습 스냅샷을 만들고 후보 모델을 학습합니다. 보호 평가에서는 고정 참조 모델 및 예측 시점까지 공개된 관측을 사용하는 비 ML 방식과 같은 표본으로 비교합니다. Model Registry에 후보 버전, 모델 파일 해시, 승격 보류 판정을 기록합니다. 후보 검토 중에는 운영 모델이 계속 서빙하며 학습 데이터가 부족하면 실행은 no-op으로 끝납니다.

공개 예제에는 합성 데이터 준비·학습·검토 파이프라인과 KServe 배포 매니페스트가 포함됩니다. [Kubeflow 파이프라인](examples/kubeflow_pipeline.py) · [KServe 예제](deployment/kserve.yaml)

## 예측 대시보드

운영 대시보드에는 개요, 실시간 예측, 정확도, 운영 상태 네 화면이 있습니다. 관심 지표를 최대 다섯 개까지 저장하고, 지표 하나를 선택해 실측과 중앙값 예측, 보정 Q90을 비교할 수 있습니다. 정확도는 최근 발행과 같은 릴리스에서 실측이 공개된 예측만 집계합니다.

실시간 예측 카드에는 최근 실측값과 대상 시각이 함께 표시됩니다. 노드의 송수신 대역폭과 패킷 18개 시계열은 실제 인터페이스 카운터에서 계산합니다. 예측 구간이 끝나고 관측값이 도착할 때까지 ‘수집 대기’로 표시합니다.

기본 목록에서는 비활성 워크로드를 숨깁니다. 드롭 사유별 카운터가 제공되지 않는 경우 ‘원천 미제공’에서 예측을 확인할 수 있습니다. 누락된 표본은 정확도 계산에서 제외하며, 같은 대상의 관측이 재개되면 기본 목록에 복귀합니다.

[![합성 데이터로 표시한 관심 지표와 Q50·Q90 차트, 분야별 정확도](docs/images/cnet-overview-ko.png)](docs/images/cnet-overview-ko.png)

*운영 화면에 합성 데이터를 넣은 예시입니다. 가로축은 각 예측 구간의 종료 시각입니다. 파란 음영은 Q50과 Q90 사이를 나타냅니다. [지표 해석](docs/design.md#operating-dashboard)*

## 이전 대시보드와 실험 화면

[![실측 및 Q50–Q90 밴드를 표시한 실제 CNET 예측 차트](docs/images/cnet-forecast-best-ko.png)](docs/images/cnet-forecast-best-ko.png)

*실시간 예측 탭에서 12월 3일 23:00부터 4일 00:00까지(KST)의 5분 송신·수신 대역폭을 조회했습니다. 실측이 모두 있고 변화가 충분한 워크로드 1시간 후보 252개 중 평균 정규화 MAE(**13.91%**)가 가장 낮았습니다. 두 차트에 보정 Q90, 실측, Q50–Q90 밴드를 표시합니다.*

[![CNET 예측 오차 히트맵과 동일 표본 모델 비교](docs/images/cnet-accuracy-6h.png)](docs/images/cnet-accuracy-6h.png)

*12월 3일 19:30부터 4일 01:30까지 6시간(KST)을 표시했습니다. 15분 히트맵의 96칸 모두에 실측과 예측이 짝지어진 표본이 있으며, 모델별 오차는 동일 표본으로 비교합니다.*

[![Cilium 제어 탭의 리소스 요청과 서비스 속도 권장값](docs/images/cnet-cilium-control.png)](docs/images/cnet-cilium-control.png)

*Cilium 제어 탭에 관측된 CPU·메모리 요청과 한도, 서비스 수신·송신 제한, ML 권장값을 표시했습니다. 운영 식별자는 치환했습니다.*

[![실제 CNET 대시보드의 추론 흐름](docs/images/cnet-inference-flow.png)](docs/images/cnet-inference-flow.png)

*실제 대시보드에서 수집, 병렬 모델·전문가 경로, 결합·보정과 발행을 보여주는 그래프입니다.*

[![Katib 실험 상세의 평행좌표 그래프](docs/images/katib-experiment-details.svg)](docs/images/katib-experiment-details.svg)

*Katib 실험 상세 화면에서 내보낸 평행좌표 그래프입니다.*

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

[로컬 예측 화면](http://127.0.0.1:8080)에서 Q50·보정 Q90·성숙 실측·비 ML 값을 비교할 수 있습니다. [구조](docs/design.md), [실험과 한계](docs/experiments.md), [검증 명령](docs/reproduce.md), [공개 범위](docs/release.md), [라이선스 검토](docs/licenses.md)를 참고하세요.

## 라이선스

CNET이 작성한 코드와 문서는 [Apache-2.0](LICENSE)을 따릅니다. 업스트림 출처는 [NOTICE](NOTICE)에 표시했습니다.
