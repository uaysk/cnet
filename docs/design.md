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
