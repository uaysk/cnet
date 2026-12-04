# Verification results

| Check | Result |
| --- | --- |
| Public CPU dependency profile | CPython 3.13.5, PyTorch 2.10.0 CPU, NumPy 2.2.6. Both the CPU and the Kubeflow environments passed their dependency consistency checks. |
| Regression suite | 10 tests passed. Coverage includes upstream-compatible state continuation, SISO/MIMO execution, expert shape and quantile order, feature causality, calibration, and fixture API reads. |
| Upstream CPU comparison | The pinned reference passed forward, step, chunk, gradient and restart checks. The 1,536-token replay's maximum output absolute error was (9.76 × 10⁻⁷). |
| Synthetic end-to-end | 13 targets and 3,683 eligible held-out measurement cells. The model emits Q50 and calibrated Q90 from supplied observation epochs; review retains the existing model. |
| Example MLOps | Kubeflow IR compiled locally with prepare, train, and review. The KServe configuration was parsed and the V2 HTTP example was exercised on loopback. |
| UI evidence | English and Korean PNGs document the benchmark findings, CNET dashboard, and Katib. The Katib capture shows 16 completed trial traces, 11 hyperparameter axes and the objective, with numeric bounds checked against the observed values. |
| Release inventory | Explicit allowlist, staged-blob comparison, text pattern scan and lossless PNG chunk inspection passed. |

Current GPU performance, deployment on a new cluster, and independent accuracy require separate verification. [Reproduce the local checks](reproduce.md)
