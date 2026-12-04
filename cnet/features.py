"""Convert released, already normalized observations into a timestamped CNET panel."""

import json
from pathlib import Path

import numpy as np

from .baselines import forecasts
from .targets import TARGETS, target_schema
from .trailing import TrailingObservations

CADENCES = (5, 30, 120, 240)


def future_targets(values, observed):
    n = len(values)
    outcome = np.zeros_like(values)
    available = np.zeros_like(observed)
    for j, (name, _, horizon, _) in enumerate(TARGETS):
        # Position t describes the completed interval (t, t + horizon].
        slots = np.arange(n - horizon)[:, None] + np.arange(1, horizon + 1)
        future = values[slots, :, j]
        complete = observed[slots, :, j].all(axis=1)
        reduction = future.max if ':max' in name else future.mean
        outcome[:n - horizon, :, j] = reduction(axis=1)
        available[:n - horizon, :, j] = complete
    return outcome, available


def fine_features(values, observed):
    state = TrailingObservations(values.shape[1:])
    result = []
    for row, valid in zip(values, observed, strict=True):
        mean, spread, count = state.advance(row, valid, all_deviations=True)
        result.append(np.concatenate((np.where(valid, row, 0), valid, mean[..., 0], spread[..., 1],
                                      count[..., 1] / state.windows[1]), axis=-1))
    return np.asarray(result, dtype=np.float32)


def build_panel(output, clock, values, observed, edges, nodes, workloads):
    output = Path(output)
    t, entities, targets = values.shape
    n = len(nodes)
    if (t < 180 or clock.shape != (t,) or not np.issubdtype(clock.dtype, np.integer)
            or np.any(np.diff(clock) != 60) or clock[0] % 60
            or observed.shape != values.shape or observed.dtype != bool
            or entities != n + len(workloads) or targets != len(TARGETS)
            or edges.shape != (t, len(workloads), n) or not np.isfinite(values[observed]).all()
            or (values[observed] < 0).any() or not np.isfinite(edges).all() or (edges < 0).any()):
        raise ValueError('invalid released sample geometry')

    values = np.where(observed, values, 0).astype(np.float32)
    labels, available = future_targets(values, observed)
    output.mkdir(parents=True, exist_ok=False)
    borders = (0, t * 5 // 10, t * 7 // 10, t)
    horizons = np.array([h for _, _, h, _ in TARGETS])
    baseline = forecasts(values, observed)
    training = np.ma.array(values[:borders[1]], mask=~observed[:borders[1]])
    scale = np.maximum(1e-6, np.ma.median(training, axis=0).filled(1)).astype(np.float32)
    for name, start, stop in zip(('train', 'validation', 'test'), borders[:-1], borders[1:], strict=True):
        rows = np.arange(start, stop)
        mature = rows[:, None] + horizons < stop
        np.savez(output / f'{name}.npz', ids=rows,
                 target=labels[rows], mask=available[rows] & mature[:, None],
                 anchors=baseline[rows][..., (0, 1, 3)], baseline=baseline[rows])

    fast = fine_features(values / scale, observed)
    right = np.empty((t, len(CADENCES)), dtype=np.int64)
    signals = np.where(observed, values / scale, 0)
    augmented = np.concatenate((signals[:, :n], signals.mean(axis=1, keepdims=True)), axis=1)
    for i, step in enumerate(CADENCES):
        # Release context at the right edge of complete windows.
        released = np.arange(step - 1, t, step)
        frames = [augmented[end + 1 - step:end + 1].mean(axis=0) for end in released]
        right[:, i] = np.searchsorted(released, np.arange(t), side='right') - 1
        if len(frames) == 0:
            frames = [np.zeros_like(augmented[0])]
        np.save(output / f'branch-{i}.npy', np.asarray(frames, dtype=np.float32))

    training_rows = (np.arange(borders[1])[:, None] + horizons < borders[1])[:, None]
    peak = np.array([
        np.quantile(labels[:borders[1], :, j][(available[:borders[1]] & training_rows)[..., j]], .9)
        for j in range(targets)
    ], dtype=np.float32)
    arrays = dict(fine=fast[:, :n], work=fast[:, n:], active=observed.any(axis=-1),
                  clock=clock, right=right, edges=edges.astype(np.float32), **{
                      'target-scale': scale, 'peak-threshold': peak,
                  })
    for name, array in arrays.items():
        np.save(output / f'{name}.npy', array)
    metadata = dict(nodes=list(nodes), workloads=list(workloads), targets=target_schema(),
                    fast_width=fast.shape[-1], workload_width=fast.shape[-1], branch_widths=[targets] * len(CADENCES))
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata
