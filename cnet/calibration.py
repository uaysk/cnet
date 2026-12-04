"""Finite-sample Q90 residual calibration from mature observations."""

import numpy as np


def correction(values):
    ordered = np.sort(values.astype(np.float64))
    if not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError('calibration target lacks finite mature support')
    rank = min(len(ordered), int(np.ceil(.90 * (len(ordered) + 1)))) - 1
    return float(ordered[rank])


def fit_q90(actual, q90, valid):
    if not actual.shape == q90.shape == valid.shape or actual.ndim != 3:
        raise ValueError('expected matching time × entity × target arrays')
    residual = actual - q90
    return np.array([
        correction(residual[..., target][valid[..., target]])
        for target in range(residual.shape[-1])
    ])


def apply_q90(q50, raw_q90, offset):
    return np.maximum(q50, raw_q90 + offset)
