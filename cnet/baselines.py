"""Causal persistence, EWMA, and empirical Q90 for a completed observation stream."""

import warnings

import numpy as np

METHODS = ('last_value', 'ewma10', 'ewma40', 'rolling_q90')


def forecasts(values, observed, window=40):
    if values.shape != observed.shape or values.ndim != 3 or window < 1:
        raise ValueError('expected matching time × entity × target arrays')
    shape = values.shape[1:]
    last = np.zeros(shape, dtype=np.float32)
    estimates = [last.copy(), last.copy()]
    ever = np.zeros(shape, dtype=bool)
    result = np.zeros((*values.shape, len(METHODS)), dtype=np.float32)
    for t, (row, mask) in enumerate(zip(values, observed, strict=True)):
        last = np.where(mask, row, last)
        for i, span in enumerate((10, 40)):
            smooth = estimates[i] + (2 / (span + 1)) * (row - estimates[i])
            estimates[i] = np.where(mask, np.where(ever, smooth, row), estimates[i])
        ever |= mask
        start = max(0, t + 1 - window)
        sample = np.where(observed[start:t + 1], values[start:t + 1], np.nan)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            quantile = np.nanquantile(sample, .9, axis=0)
        result[t] = np.stack((last, *estimates, np.where(np.isfinite(quantile), quantile, last)), axis=-1)
    return result


def choose(actual, valid, candidates):
    if not valid.any(axis=(0, 1)).all():
        raise ValueError('each target needs observations in the selection window')
    absolute = np.abs(candidates - actual[..., None])
    errors = np.where(valid[..., None], absolute, 0).sum(axis=(0, 1))
    return np.argmin(errors, axis=-1)


def select(candidates, best):
    return np.take_along_axis(candidates, np.asarray(best)[None, None, :, None], axis=-1)[..., 0]
