# Verification results

## December 2026 refit verification

The final verification covered 36 backbone and 288 specialist training runs including controls and inner fits. It checked training masks and per-epoch cell counts against eligible history. Recomputing scores for the three seeds and their ensemble, with and without state, matched the saved results in five windows (40 comparisons). The ensemble met all coverage requirements. One individual seed missed the per-node CPU requirement on the supplementary weekly window.

P40 tests included 26 forced state restores across regular and recovery windows. The maximum absolute difference from batch output after normalization was 0.00000858. These are replay checks on historical inputs. [Accuracy and timing](validation.md) · [Review the aggregate results](reproduce.md#check-the-published-aggregates)

## Serving checks

The online adapter reconstructed inputs for 120 regular and 120 recovery timestamps. The largest normalized difference from the archived P40 predictions was 0.00000763. A separate three-request test ran in an isolated instance of the serving image with the production GPU settings. The maximum normalized difference between CPU and P40 outputs was 0.00000252.

The test checked that a modified input failed verification, a repeated request returned the same response and the saved state reproduced the response after each restart. It also masked one unavailable group of drop observations and checked that the model suppressed that alert. These checks measure implementation consistency. Forecast accuracy still requires subsequent observations.

The first production forecast from this refit was acknowledged at 06:53 KST on December 27, 2026. The checks matched the acknowledged response, saved checkpoint, observation request and displayed Q50 and Q90 values for all 569 series. The previous model issued the 06:52 forecast. The [historical comparison](validation.md) predates this switch.

### Dashboard checks after activation

The first 24 consecutive issues, from 06:53 through 07:16 KST, yielded 13,656 Q50 and Q90 pairs. Every pair in the chart feed matched the archived response. Recomputing the four [accuracy measures](design.md#operating-dashboard) from 5,260 available observations agreed with all 288 time and target groups across the five selectable ranges. The first delayed status snapshot matched 474 observations from the same release. These counts describe a short integration check. The nine-day evaluation remains the basis for the reported model scores.

An offline CPU check restored the first 23 saved states and reproduced the corresponding forecasts within tolerance. The maximum normalized absolute differences from the P40 were approximately 0.00000061 for Q50 and 0.00000329 for Q90. Authenticated browser tests exercised 36 views with temporary local credentials in Korean and English at widths from 320 to 1440 pixels. Separate HTTPS checks verified the deployed files and rejection of unauthenticated data requests.

### Node network measurements

The collection update restored measurements for all 18 node traffic series. At 08:48 KST on December 27, a separate run of the original evaluation calculation reproduced all 1,920 node observations exactly. The check found no changes to the 61,452 forecast pairs and 45,328 existing observations saved before the update. Recomputing the accuracy measures matched 1,550 groups across all five display ranges. The delayed status snapshot matched all 495 available measurements, including the 18 node traffic measurements.

The latest hour contained measurements for 495 of 569 series. Nine inactive workloads accounted for 72 series. Two node and drop-reason combinations lacked a reported counter. The dashboard kept these 74 series out of the default list. The counts can change as workloads and counters return. Browser checks of the updated interface covered 44 views, including inbound traffic and the unreported counters.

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
