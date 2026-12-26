# Design

## December 2026 refit

The [nine-day evaluation](validation.md) used a stateful Mamba-3 model and eight specialist networks. The resource paths model CPU transitions, memory peaks, joint resource changes, ordered levels, duration and short-term variation. Two other networks model workload transfers and drop timing. The ensemble combines three seeds with fitted tree models, historical conditional distributions and target-specific calibration.

```mermaid
flowchart TD
    A[Released measurements and availability times] --> B[Minute features and gap masks]
    L[Logs] --> R[Rules and recurring templates]
    R -->|Unmatched messages| E[Frozen compact BERT]
    R --> S[Stateful Mamba-3]
    E --> S
    B --> S
    B --> X[Specialists and historical estimates]
    S --> C[Target-specific combination and calibration]
    X --> C
    C --> Q[Ordered Q50 and Q90 forecasts]
```

Log processing uses 20 rules and 64 recurring templates. A frozen two-layer BERT encoder with 4,385,920 parameters handles the remaining text. The refit updates the forecast models while keeping encoder weights fixed. Features respect observation availability and reset temporal context at collection gaps. Calibration is fit within the historical prefix of each fold.

## Earlier benchmark and public example

```mermaid
flowchart LR
    A[Released observation] --> B[Minute alignment and availability masks]
    B --> C[Fine, workload, and multirate context tensors]
    C --> P[Primary Mamba-3]
    C --> Q[Alarm Mamba-3]
    C --> R[Recent-context Mamba-3]
    C --> S[TSMixer]
    C --> T[Physical, drop, storage, and local experts]
    P --> U[Target routing and combination]
    Q --> U
    R --> U
    S --> U
    T --> U
    U --> V[Ordered Q50 and calibrated Q90]
    V --> W[Issued forecast and target time]
```

Prometheus and Netdata supply the production observation streams. Cilium drop categories are tracked separately from traffic and resource targets. A finalized minute carries event and availability axes. Future targets are computed after their complete 5- or 15-minute windows close.

The shipped [forecast core](../cnet/model.py) contains the adopted state, placement aggregation, sparse-lane processing, optional timestamp-aware packing, multirate contexts, and ordered log-scale quantile head. [Expert kernels](../cnet/expert_kernels.py) contain the physical readout, drop-neighbor matching, storage occurrence, and local traffic calculation. [The expert operators](../cnet/forecast_experts.py) include the selected physical TCN and conditional traffic quantile model. The earlier private release combined primary, alarm, recent-context, and temporal MLP arms with the experts and per-target routing. The synthetic workflow uses the reusable fit head and synthetic training weights.

The Pascal port keeps the recurrent state, previous K/V, and cumulative angle in FP32. It provides eager reference and chunked SISO/MIMO implementations, on-device recurrent processing, and fixed-shape CUDA Graph helpers. The compiled SM61 launcher verifies the supplied kernel binary against its hash and specialization before binding it. Public distribution contains the source kernels and requires a compatible external CUDA runtime.

Training, calibration and test windows are chronological. A target crossing a split boundary is invalid even when its label appears later. Scaling, baselines and the Q90 residual correction are fitted before test scoring. The fixture's selected baselines are persistence, EWMA10, EWMA40, and rolling empirical Q90.

The standalone production dashboard reads confirmed forecast records and keeps historical forecasts beside measured actuals. The local demo implements a smaller explorer and KServe V2 HTTP entry point over the project's synthetic fixture. The sample Kubeflow pipeline exports a review artifact and retains the incumbent configuration.

## Minute-by-minute inference

The CPU service prepares features from released telemetry and normalized log bins while it waits for the next observation. At the forecast origin, it joins the current observation with the prepared history. The receiver verifies the model release, observation time, request identity, tensor layout and input digest before evaluating the ensemble. This keeps the history for one request from being used for another.

The P40 maintains a separate state for each seed and specialist. A gap ends the contiguous history. Restarting from a committed checkpoint restores the recurrent state, pooling state and most recent response. Repeating that request returns the response already issued. An unavailable drop observation contributes no alarm score.

## Operating dashboard

The four views share an authenticated feed of confirmed issues. Each timestamp marks the end of a 5- or 15-minute forecast window. The chart keeps the median and calibrated Q90 visible while the observation is pending. It leaves gaps for missing timestamps.

The overview opens on one series and keeps up to five pinned series in the browser. Select a watchlist entry to inspect it, or search by metric, node or workload in the forecast view. Choose a range from 1, 3, 6, 12 or 24 hours. The plot trims unused space before the first available point when a release has a short history.

Each of three nodes has inbound and outbound byte rates for 5 and 15 minutes and packet rates for 5 minutes. The collector integrates the differences between consecutive counter samples over their exact overlap with each UTC minute. A measurement requires a single series covering every minute of the target window. Counter resets, gaps over 80 seconds and ambiguous sources invalidate the affected windows. The collector waits at least five seconds after the last sample and records the time it obtained the result. A backfill can fill empty observations for confirmed forecasts in the current release. It preserves previous measurements and quantiles.

Workloads leave the default list when the issued activity mask goes inactive. Previously saved pins retain the original identities. A replacement workload with another ID cannot supply a measurement for an older forecast. A missing drop counter appears under “Unreported”. Only measured values, including observed zeros, enter the accuracy calculation. The status view separates the number of forecasts issued from the number of series with measurements in the past hour.

Accuracy is computed for the release that produced the latest confirmed issue. Both forecasts and the actual must be present, the target window must have closed and the observation must have been released. Counts and loss sums are pooled across matched samples before division. The dashboard uses the natural units of each family and the [fixed validation limits](validation.md) use separate frozen scales.

| Measure | Reading |
| --- | --- |
| Q50 MAE | Mean absolute difference between the actual and the median forecast. |
| Q90 pinball loss | Mean absolute difference weighted by 0.9 when the actual exceeds Q90 and 0.1 otherwise. |
| Q90 coverage | Share of actuals at or below Q90, with a reference line at 90%. |
| Mean Q90 excess | Sum of positive exceedances divided by the number of matched samples. |
