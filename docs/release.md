# Public release inventory

The December 2026 update adds [aggregate validation results](validation.md) and [per-metric data](validation.csv). The public examples continue to train synthetic fixtures. Aggregate reports include no raw measurements, log messages, operational configuration or weights.

[Tracked file inventory and SHA-256](release-manifest.json) records the explicit public allowlist. The initial Git history contains the assembled source and readmes.

| Included | Scope |
| --- | --- |
| `mamba3_p40/`, `tools/` | Pascal SISO/MIMO, CUDA Graph, FP32 kernels and original regression/benchmark tools. The separately documented DP4A module supports reproduction of its tradeoff measurements. |
| `cnet/`, `examples/` | Reused forecast core, fit head, expert kernel math, scoring, public feature and calibration adapters, inference API, synthetic data and local UI. |
| `deployment/`, `locks/`, `tests/` | Local-test manifests, exact environment profiles and regression tests. |
| `docs/` and root READMEs | Architecture, measured limits, license review, actual UI captures with bounded visible content, and reproduction instructions. |

| Excluded | Reason |
| --- | --- |
| Production manifests, grants, identity and authorization files | Runtime permissions, deployment identities and private topology belong to the operator-controlled environment. |
| Original telemetry, raw traces, internal histories and notebooks | They can expose live observations, paths and sensitive values. |
| Model checkpoints, expert parameter banks and compiled CUDA binaries | Distribution rights, payload size and private-data lineage. Source and synthetic model training are included. |
| Unselected candidate implementations | Historical results and reasoning are summarized. The retained benchmarking surface exercises relevant adopted and comparison paths. |
| Credentials, local agent configuration, private Git history, and generated dependencies | Publication boundary and reproducibility. |

CNET-authored code and documentation are distributed under [Apache-2.0](../LICENSE). See the [license and provenance review](licenses.md) for third-party terms. The public reference can regenerate and fit a synthetic panel. The exact private ensemble requires its own fitted expert parameters and data, and independent accuracy and temporal gates remain unconfirmed.

The publication branch is `main`.

```bash
git push -u origin main
```
