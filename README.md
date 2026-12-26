# CNET · Network and resource forecasts on Tesla P40

[한국어](README.ko.md)

CNET applies stateful Mamba-3 to network, resource, and Cilium drop telemetry. It includes a Pascal-compatible implementation and a local synthetic workflow for training, forecasting, calibration, evaluation, and review.

## Current deployment

The full-history Mamba-3 refit began issuing live forecasts on December 27, 2026 at 06:53 KST. The dashboard matched the median and calibrated Q90 for all 569 displayed series to the first confirmed response. It includes only predictions from the same release in the live accuracy view. [Serving checks](docs/verification.md#serving-checks)

## December 2026 validation

The full-history Mamba-3 refit met **5 of 12 fixed error limits** across three consecutive 72-hour windows. On 6,385,314 eligible measurements, Q50 normalized MAE was **56.02% lower** and Q90 pinball loss was **63.54% lower** than the forecasts originally issued. The previous candidate already used all eligible history and produced identical predictions.

| Window | Weighted loss J ↓ | Limits met |
| --- | ---: | ---: |
| Dec 17–20 | 1.475435 | 7/12 |
| Dec 20–23 | 1.388305 | 6/12 |
| Dec 23–26 | 1.591567 | 1/12 |
| **Nine-day mean** | **1.485102** | **5/12** |

The largest errors relative to the limits concerned peak memory and traffic. All five coverage checks passed for the ensemble. These periods were reused during development. [All twelve metrics and uncertainty](docs/validation.md) · [Aggregate CSV](docs/validation.csv) · [Model design](docs/design.md)

## Earlier comparison with non-ML methods

[![CNET model diagram with parallel Mamba-3, TSMixer and expert paths, plus node and workload forecast errors](docs/images/cnet-key-findings-model-en.png)](docs/images/cnet-key-findings-model-en.png)

The earlier benchmark model combined three stateful Mamba-3 branches, TSMixer, and specialized experts to produce Q50 and calibrated Q90 for each target. On the common development benchmark, CNET had the lowest error on 11 of 12 metrics against the 13 non-ML methods shown. [Model design](docs/design.md) · [Evaluation and runtime measurements](docs/experiments.md)

## Forecast errors on the common development benchmark

The common development benchmark covered 70 entities, 13 targets, 690 forecast origins and 388,671 valid cells overall. The image compares CNET with the 13 selected non-ML methods. Teal marks the lowest error in each row and a purple outline marks the best non-ML method. The last column reports relative and absolute differences from that non-ML score. Negative values indicate lower CNET error. A dash indicates that a method has no applicable score. Independent evaluation is pending. [Scoring implementation](cnet/scoring.py)

[![CNET and 13 non-ML methods compared across 12 error metrics, with row winners and the gap to the best non-ML method](docs/images/cnet-forecast-error-matrix-en.png)](docs/images/cnet-forecast-error-matrix-en.png)

## MLOps

Prometheus and Netdata feed time-aligned observations into the active KServe release. The dashboard pairs forecasts with actuals and tracks serving status, error, and data quality.

[![CNET MLOps lifecycle from telemetry collection to KServe inference and monitoring, with Kubeflow candidate training, protected evaluation, and Registry](docs/images/cnet-mlops-lifecycle-en.png)](docs/images/cnet-mlops-lifecycle-en.png)

Kubeflow Pipelines freezes mature data in chronological splits, refits a candidate, and evaluates it against a fixed reference and causal non-ML baselines on matching samples. Model Registry stores the candidate version, artifact digest, and hold decision. The active release continues serving during candidate review, and an insufficient training snapshot yields a no-op.

The public examples provide a synthetic prepare–train–review pipeline and a KServe deployment manifest. [Kubeflow pipeline](examples/kubeflow_pipeline.py) · [KServe example](deployment/kserve.yaml)

## Forecast dashboard

The operating dashboard has four views for the overview, forecasts, accuracy and service status. Use the watchlist to compare up to five series, then select a metric to inspect its actuals, median forecast and calibrated Q90. Accuracy includes only confirmed forecasts from the latest issued release with observations available at the time of review.

Each forecast card shows the latest measurement and its target time. The 18 node network series use interface counters for inbound and outbound bandwidth and packet rates. “Pending” means the forecast window is still open or the measurement has yet to arrive.

The main list hides inactive workloads. Select “Unreported” to inspect forecasts for drop reasons with no reported counter. Missing measurements are excluded from accuracy calculations. Series return to the main list when the original source resumes reporting.

[![CNET overview with a watchlist, Q50 and Q90 chart, and accuracy by family using synthetic data](docs/images/cnet-overview-en.png)](docs/images/cnet-overview-en.png)

*The screenshot uses synthetic data in the deployed interface. Times on the chart mark the end of each forecast window. The blue band spans Q50 to Q90. [How to read the scores](docs/design.md#operating-dashboard)*

## Earlier dashboard and experiment captures

[![Actual CNET dashboard forecast charts with observed values and Q50–Q90 bands](docs/images/cnet-forecast-best-en.png)](docs/images/cnet-forecast-best-en.png)

*The Live Forecasts tab shows 5-minute transmit and receive bandwidth from Dec 3 at 23:00 to Dec 4 at 00:00 KST. This hour had the lowest average normalized MAE (**13.91%**) among 252 one-hour workload windows with complete, varying TX and RX observations. Both charts show calibrated Q90, observations and the Q50–Q90 band.*

[![CNET forecast-accuracy heatmap and common-sample model comparison](docs/images/cnet-accuracy-6h-en.png)](docs/images/cnet-accuracy-6h-en.png)

*The accuracy view shows six hours, from Dec 3 at 19:30 to Dec 4 at 01:30 KST. All 96 heatmap cells contain matched forecasts and observations. The model comparison uses common samples.*

[![Cilium control tab with resource requests and network rate recommendations](docs/images/cnet-cilium-control-en.png)](docs/images/cnet-cilium-control-en.png)

*The Cilium tab shows observed CPU and memory requests and limits, service RX/TX limits, and ML recommendations. Infrastructure identifiers are replaced.*

[![Captured CNET dashboard inference graph](docs/images/cnet-inference-flow-en.png)](docs/images/cnet-inference-flow-en.png)

*Actual CNET dashboard graph showing telemetry ingestion, parallel recurrent and expert paths, calibration, and final output.*

[![Katib parallel coordinates chart](docs/images/katib-experiment-details.svg)](docs/images/katib-experiment-details.svg)

*Parallel coordinates chart exported from Katib Experiment details.*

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

See the [architecture](docs/design.md), [test and deployment commands](docs/reproduce.md), [release inventory and limitations](docs/release.md), and [license review](docs/licenses.md).

## License

CNET-authored code and documentation use [Apache-2.0](LICENSE). [NOTICE](NOTICE) records upstream attribution.
