# CNET · Tesla P40 네트워크·리소스 예측

CNET은 Mamba-3 상태를 이어 쓰며 네트워크 트래픽, 리소스 사용량, Cilium 드롭을 예측합니다. Pascal 호환 구현과 합성 데이터로 학습·예측·보정·평가하는 예제를 제공합니다.

## 주요 시사점

- 기존 P40 비교에서 CUDA Graph를 적용한 FP32 요청의 중앙 지연은 **2.72ms에서 0.840ms**로 줄었습니다.
- 공통 개발 평가 **690개 원점, 13개 타깃, 388,671셀**에서 선택한 모델의 강화 비 ML 상한 충족은 **0/12**였습니다. 독립 평가 성능은 미확정입니다.
- 관측 시각, 실제 가용 시각, 예측 발행 시각을 구분합니다. 차트는 5분·15분 예측을 타깃 구간 종료 시각에 놓고 실제값과 같은 시점에서 비교합니다.
- 공개 예제는 합성 입력으로 채택 모델의 공통 구조를 학습·검증합니다. 실제 운영 결합 모델을 재구성하려면 비공개 관측과 전문가 모델의 학습 결과물이 필요합니다.

## 작업과 결과 화면

![실제 CNET 대시보드의 추론 흐름](docs/images/cnet-inference-flow.png)

*실제 대시보드에서 수집, 병렬 모델·전문가 경로, 결합·보정과 발행을 보여주는 그래프 영역입니다.*

![Kubeflow Pipelines 정기 실행 설정 화면](docs/images/kubeflow-run-settings.png)

*Kubeflow Pipelines의 실제 실행 설정 폼에 확인한 주기와 동시 실행 제한을 표시했습니다.*

![Katib 실험 상세 화면](docs/images/katib-experiment-details.png)

*실제 Katib UI에 지정한 CNET 다변량 TPE 실험의 성공 trial 14개를 표시했습니다. 내부 식별자는 치환했습니다.*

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
