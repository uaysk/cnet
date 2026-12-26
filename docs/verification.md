# Verification results

## December 2026 refit verification

The final verification covered 36 backbone and 288 specialist training runs including controls and inner fits. It checked training masks and per-epoch cell counts against eligible history. Recomputing scores for the three seeds and their ensemble, with and without state, matched the saved results in five windows (40 comparisons). The ensemble met all coverage requirements. One individual seed missed the per-node CPU requirement on the supplementary weekly window.

P40 tests included 26 forced state restores across regular and recovery windows. The maximum absolute difference from batch output after normalization was 0.00000858. These are replay checks on historical inputs. [Accuracy and timing](validation.md) · [Review the aggregate results](reproduce.md#check-the-published-aggregates)

## Public reference checks

| Check | Result |
| --- | --- |
| Public CPU dependency profile | CPython 3.13.5, PyTorch 2.10.0 CPU, NumPy 2.2.6. Both the CPU and the Kubeflow environments passed their dependency consistency checks. |
| Regression suite | 10 tests passed. Coverage includes upstream-compatible state continuation, SISO/MIMO execution, expert shape and quantile order, feature causality, calibration, and fixture API reads. |
| Upstream CPU comparison | The pinned reference passed forward, step, chunk, gradient and restart checks. The 1,536-token replay's maximum output absolute error was (9.76 × 10⁻⁷). |
| Synthetic end-to-end | 13 targets and 3,683 eligible held-out measurement cells. The model emits Q50 and calibrated Q90 from supplied observation epochs; review retains the existing model. |
| Example MLOps | Kubeflow IR compiled locally with prepare, train, and review. The KServe configuration was parsed and the V2 HTTP example was exercised on loopback. |
| UI evidence | The updated [English](images/cnet-overview-en.png) and [Korean](images/cnet-overview-ko.png) overviews show synthetic inputs in the operating interface. Earlier captures document the prior dashboard and benchmark findings. The Katib chart is an SVG. |
| Release inventory | Explicit allowlist, staged-blob comparison, text pattern scan and lossless PNG chunk inspection passed. |

Current GPU performance, deployment on a new cluster, and independent accuracy require separate verification. [Reproduce the local checks](reproduce.md)
