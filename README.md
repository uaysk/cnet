# CNET · Network and resource forecasts on Tesla P40

[한국어](README.ko.md)

CNET applies stateful Mamba-3 to network, resource, and Cilium drop telemetry. It includes a Pascal-compatible implementation and a local synthetic workflow for training, forecasting, calibration, evaluation, and review.

## Key findings

[![P40 latency comparisons for Triton fusion and CUDA Graph, a forecast issuance timeline, and the 690-origin development benchmark](docs/images/cnet-key-findings-en.png)](docs/images/cnet-key-findings-en.png)

Historical P40 measurements. Triton fusion reduced a single eager step from **2.05 ms to 0.384 ms** and a step inside CUDA Graph from **0.253 ms to 0.109 ms**. CUDA Graph reduced the median resident CNET request from **2.72 ms to 0.840 ms**. [Benchmark details](docs/experiments.md#runtime-checks)

## Forecast errors on the common development benchmark

The selected CNET model and 19 non-ML methods were evaluated on the same development benchmark (70 entities, 13 targets, 690 forecast origins and 388,671 valid cells overall). Each row shows the lowest recorded applicable non-ML score for that metric. Lower is better. The last column shows `100 × (ML / non-ML − 1)`. nMAE is normalized mean absolute error. Q90 exceedance measures the normalized amount by which the observation exceeds Q90. Independent evaluation is pending. [Scoring implementation](cnet/scoring.py)

| ID | Error metric | CNET ML | Best non-ML | Non-ML method | ML error difference |
| --- | --- | ---: | ---: | --- | ---: |
| M01 | Agent CPU nMAE | 0.01660167 | 0.01820161 | `historical-residual-selection` | -8.79% |
| M02 | Agent memory (WSS) nMAE | 0.01526505 | 0.01546493 | `markov-state-residual` | -1.29% |
| M03 | Agent CPU Q90 pinball loss | 0.00645234 | 0.00661485 | `historical-residual-selection` | -2.46% |
| M04 | Agent memory Q90 pinball loss | 0.00406551 | 0.00442678 | `ewma10` | -8.16% |
| M05 | Agent CPU normalized Q90 exceedance | 0.00280926 | 0.00079660 | `seasonal-naive-24h` | +252.66% |
| M06 | Agent memory normalized Q90 exceedance | 0.00127618 | 0.00216386 | `last-value` | -41.02% |
| M07 | Node traffic nMAE | 0.24623202 | 0.30349551 | `historical-residual-selection` | -18.87% |
| M08 | Workload traffic nMAE | 0.07193613 | 0.07357446 | `historical-residual-selection` | -2.23% |
| M09 | Peak traffic nMAE | 0.53496949 | 0.60234043 | `ewma40` | -11.18% |
| M10 | Workload CPU and memory nMAE | 0.03336157 | 0.03807035 | `ewma40` | -12.37% |
| M11 | Cilium drops nMAE | 0.29315249 | 0.29321409 | `rolling-quantile-60m` | -0.02% |
| M12 | Cilium drops Q90 pinball loss | 0.15104670 | 0.15977924 | `markov-state-residual` | -5.47% |

## Project evidence

[![Actual CNET dashboard forecast charts with observed values and Q50–Q90 bands](docs/images/cnet-forecast-best-en.png)](docs/images/cnet-forecast-best-en.png)

*The Live Forecasts tab shows 5-minute transmit and receive bandwidth from Dec 3 at 23:00 to Dec 4 at 00:00 KST. This hour had the lowest average normalized MAE (**13.91%**) among 252 one-hour workload windows with complete, varying TX and RX observations. Both charts show calibrated Q90, observations and the Q50–Q90 band.*

[![CNET forecast-accuracy heatmap and common-sample model comparison](docs/images/cnet-accuracy-6h-en.png)](docs/images/cnet-accuracy-6h-en.png)

*The accuracy view shows six hours, from Dec 3 at 19:30 to Dec 4 at 01:30 KST. All 96 heatmap cells contain matched forecasts and observations. The model comparison uses common samples.*

[![Cilium control tab with resource requests and network rate recommendations](docs/images/cnet-cilium-control-en.png)](docs/images/cnet-cilium-control-en.png)

*The Cilium tab shows observed CPU and memory requests and limits, service RX/TX limits, and ML recommendations. Infrastructure identifiers are replaced.*

[![Captured CNET dashboard inference graph](docs/images/cnet-inference-flow-en.png)](docs/images/cnet-inference-flow-en.png)

*Actual CNET dashboard graph showing telemetry ingestion, parallel recurrent and expert paths, calibration, and final output.*

[![Katib Experiment details with all 16 trial traces and all hyperparameter axes](docs/images/katib-experiment-details-full.png)](docs/images/katib-experiment-details-full.png)

*The official Katib UI shows all 16 completed trial traces across Objective and the 11 hyperparameter axes. Numeric axes have padding around the observed values. Experiment and trial identifiers are replaced.*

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
