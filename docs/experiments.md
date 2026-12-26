# Experimental decisions and limits

## December 2026 rolling evaluation

The [full-history evaluation](validation.md) reports the originally issued forecasts, all twelve limits, three chronological test windows, a matched state removal control, and P40 replay timing. The refit met five limits on average and one in the last window. The [CSV](validation.csv) contains only aggregate measurements. The example workflow uses a separate synthetic panel.

## Earlier production comparison

The selected representative was the seed-19 Agent CPU phase/regime P40 model with the integrated four-arm release. Its common development objective was **2.039765254**. The Longhorn renewal-clock candidate reached **2.038553663** on the same supported comparisons, a **0.0594%** improvement. Its paired traffic metrics moved in the favorable direction. The integrated deployment therefore retained the incumbent pending a substantive system-level gain and temporal verification.

The common development population contained **70 entities, 13 targets, 690 origins, and 388,671 valid cells**. The [12-metric comparison](../README.md#forecast-errors-on-the-common-development-benchmark) shows the selected stateful model and 13 non-ML methods, with row winners and differences from the best shown non-ML score. The full historical evaluation included 19 non-ML methods. The runnable fixture exercises the four causal display baselines and is scored on separate synthetic labels. Independent evaluation and the final temporal gate (G08) are unconfirmed. The research latency gate G07 remains separate from successful operations and the older kernel microbenchmarks.

| Candidate | Recorded result and disposition |
| --- | --- |
| FP32 Triton recurrence and CUDA Graph | Numerical comparisons passed for the tested configurations. The deployed GPU path uses the resident FP32 approach. |
| Microbatch and resident graph slots | The representative four-entity comparison fell from 9.94 ms sequential to 3.07 ms batched. Resident slots brought the same comparison to 2.72 ms. |
| FP32 tiled chunking and head fusion | Tiled prefill improved the tested GPU path. Short, prepared-request savings did not predict whole-service latency. |
| Historical DP4A projection/state variants | A packed microkernel improved in some shapes. The whole-request comparison was 0.621 ms FP32 and 0.623 ms with DP4A, so FP32 remains the default. |
| Longhorn renewal-clock route | Small common-support improvement, with insufficient evidence to replace the integrated serving route. |
| Blanket TSMixer / ModernTCN substitutions | Earlier all-target substitutions failed to improve their matched development controls. The selected TSMixer and physical TCN act on targeted routes. |
| Global target adapters, fixed EWMA blends, and shared combinations | Local gains varied by target or fold. No uniform advantage supported these substitutions as default. |
| Hybrid and repeated mixer trials | Earlier partitions shared target times. Later separated trials were useful for screening, while independent temporal confirmation remains open. |

## Runtime checks

The Triton step fuses RMS normalization, rotation, trapezoidal state updates, and gated readout after input projection. On P40, fusion reduced the eager single step from **2.05 to 0.384 ms** and the step inside an existing CUDA Graph from **0.253 to 0.109 ms**. The historical P40 comparison measured **2.72 → 0.840 ms** median for the resident CNET request after graph capture. Prepared benchmark requests and production end-to-end latency measure different work. Performance numbers are historical samples on one runtime and workload shape.

The release preparation checked the public CPU profile against the [pinned Mamba upstream](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa). It covers forward, chunk and step execution, gradient comparison, long state replay and stream restart. The repository also provides local SISO/MIMO and synthetic workflow regression tests. [Run instructions](reproduce.md)
