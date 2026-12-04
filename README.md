# CNET · Network and resource forecasts on Tesla P40

CNET applies stateful Mamba-3 to network, resource, and Cilium drop telemetry. It includes a Pascal-compatible implementation and a local synthetic workflow for training, forecasting, calibration, evaluation, and review.

## Key findings

- CUDA Graph brought the FP32 resident request median from **2.72 ms to 0.840 ms** in the historical P40 comparison. The FP32 path retains recurrent state across requests.
- The common development benchmark covered **690 origins, 13 targets, and 388,671 scored cells**. The selected integrated model met **0 of 12** stricter non-ML ceilings. The independent evaluation remains unmeasured.
- The production pipeline keeps **event time, observation availability, and forecast issuance** separate. A 5- or 15-minute forecast is placed at its target-window end. Actuals and non-ML comparisons use available, aligned measurements.
- The public synthetic workflow fits and checks the reused forecasting core without cluster credentials. Recreating the complete fitted production pipeline requires its private data, expert parameters, and environment.

## Project evidence

![Captured CNET dashboard inference graph](docs/images/cnet-inference-flow.png)

*Actual CNET dashboard graph. The capture shows telemetry ingestion, parallel recurrent and expert paths, calibration, and final output.*

![Kubeflow recurring run trigger settings](docs/images/kubeflow-run-settings.png)

*Kubeflow Pipelines recurring-run form with the observed trigger settings transcribed into the official UI. The public example pipeline has prepare, train, and review stages.*

![Katib experiment details for a completed CNET study](docs/images/katib-experiment-details.png)

*Actual Katib Experiment details UI displaying the selected multivariate TPE study with 14 successful trials. Internal identifiers are replaced.*

## Run locally

The tested CPU lock targets Linux x86-64 and CPython 3.13. Set up the environment once, then the smoke workflow runs offline.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r locks/cpu-py313-linux-x86_64.txt
.venv/bin/python -B -m cnet smoke runs/smoke --epochs 2
.venv/bin/python -B -m cnet review runs/smoke/evaluation.json
.venv/bin/python -B -m unittest discover -s tests -v
.venv/bin/python -B -m cnet serve runs/smoke
```

Open [the local forecast explorer](http://127.0.0.1:8080). The service exposes a KServe V2-compatible example that runs the fitted fixture model for an input observation epoch. The smoke command writes a generated panel, weights, a forecast series, and a review-only evaluation to the requested new directory.

## Code and reproducibility

| Area | Entry point |
| --- | --- |
| SISO, MIMO, CUDA Graph, and Pascal kernels | [mamba3_p40](mamba3_p40/) |
| Forecast model, stateful training, and expert math | [cnet](cnet/) |
| Causal features, non-ML methods, and Q90 calibration | [cnet/features.py](cnet/features.py), [cnet/baselines.py](cnet/baselines.py), [cnet/calibration.py](cnet/calibration.py) |
| Synthetic dataset and smoke tests | [cnet/synthetic.py](cnet/synthetic.py), [tests](tests/) |
| KServe and Kubeflow examples | [deployment](deployment/), [Kubeflow compiler](examples/kubeflow_pipeline.py) |
| Pinned upstream comparison and P40 benchmarks | [tools](tools/), [experiment evidence](docs/experiments.md) |

See the [architecture](docs/design.md), [test and deployment commands](docs/reproduce.md), [release inventory and limitations](docs/release.md), and [license review](docs/licenses.md). [한국어 README](README.ko.md)

## License

CNET-authored code and documentation use [Apache-2.0](LICENSE). [NOTICE](NOTICE) records upstream attribution.
