# CNET · Tesla P40 네트워크·리소스 예측

[English](README.md)

CNET은 Mamba-3 상태를 이어 쓰며 네트워크 트래픽, 리소스 사용량, Cilium 드롭을 예측합니다. Pascal 호환 구현과 합성 데이터로 학습·예측·보정·평가하는 예제를 제공합니다.

## 주요 시사점

[![P40 지연 개선, 예측·실측 타임라인, 공통 개발 평가의 워크로드 트래픽 정확도](docs/images/cnet-key-findings-accuracy-ko.png)](docs/images/cnet-key-findings-accuracy-ko.png)

기존 P40 비교에서 Triton 커널 융합은 eager 단일 스텝을 **2.05ms에서 0.384ms**, CUDA Graph 내부 단일 스텝을 **0.253ms에서 0.109ms**로 줄였습니다. CUDA Graph를 적용한 GPU 상주 CNET 요청의 중앙값은 **2.72ms에서 0.840ms**로 줄었습니다. [측정 상세](docs/experiments.md#runtime-checks)

## 공통 개발 평가의 예측 오차

공통 개발 평가의 전체 범위는 개체 70개, 타깃 13개, 예측 원점 690개, 유효 셀 388,671개입니다. 이미지에는 CNET과 선택한 비 ML 방법 13종의 점수를 표시했습니다. 청록색은 지표별 최저 오차, 보라색 테두리는 최우수 비 ML 방식입니다. 마지막 열은 그 비 ML 점수를 기준으로 계산한 상대·절대 오차 차이이며 음수는 CNET 오차가 더 낮다는 뜻입니다. 대시는 해당 방법의 점수가 산출되지 않은 지표입니다. 독립 평가는 미확정입니다. [채점 구현](cnet/scoring.py)

[![CNET과 비 ML 방법 13종의 지표별 오차, 최우수 방식, CNET의 상대·절대 오차 차이](docs/images/cnet-forecast-error-matrix-ko.png)](docs/images/cnet-forecast-error-matrix-ko.png)

## 작업과 결과 화면

[![실측 및 Q50–Q90 밴드를 표시한 실제 CNET 예측 차트](docs/images/cnet-forecast-best-ko.png)](docs/images/cnet-forecast-best-ko.png)

*실시간 예측 탭에서 12월 3일 23:00부터 4일 00:00까지(KST)의 5분 송신·수신 대역폭을 조회했습니다. 실측이 모두 있고 변화가 충분한 워크로드 1시간 후보 252개 중 평균 정규화 MAE(**13.91%**)가 가장 낮았습니다. 두 차트에 보정 Q90, 실측, Q50–Q90 밴드를 표시합니다.*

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

[로컬 예측 화면](http://127.0.0.1:8080)에서 Q50·보정 Q90·성숙 실측·비 ML 값을 비교할 수 있습니다. [구조](docs/design.md), [실험과 한계](docs/experiments.md), [검증 명령](docs/reproduce.md), [공개 범위](docs/release.md), [라이선스 검토](docs/licenses.md)를 참고하세요.

## 라이선스

CNET이 작성한 코드와 문서는 [Apache-2.0](LICENSE)을 따릅니다. 업스트림 출처는 [NOTICE](NOTICE)에 표시했습니다.
