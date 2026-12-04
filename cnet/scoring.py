"""Score one set of continuous predictions against the frozen CNET targets."""

import numpy as np

import json
from pathlib import Path

_RULES = json.loads(Path(__file__).with_name('score_contract.json').read_bytes())['metrics']
LIMITS = tuple(row['upper'] for row in _RULES)
WEIGHTS = tuple(row['weight'] for row in _RULES)
METRICS = tuple(row['name'] for row in _RULES)


def ceilings(values, limits=LIMITS):
    """Apply one version's absolute thresholds to fixed, ordered observed losses."""
    metrics,ratios = {},[]
    for i,(key,value,cap) in enumerate(zip(METRICS,values,limits,strict=True),1):
        ratio = None if value is None else value/cap
        metrics[f'M{i:02}'] = dict(name=key,value=value,upper=cap,passed=None if value is None else value<=cap,
                                   relative_gap=None if ratio is None else ratio-1)
        if ratio is not None:
            ratios.append(ratio)
    return dict(metrics=metrics,passed=sum(row['passed'] is True for row in metrics.values()),
                weighted_ratio=float(sum(w*r for w,r in zip(WEIGHTS,ratios,strict=True))) if len(ratios)==12 else None,
                worst_excess=max(0.,max(ratios,default=0.)-1))


def summarize(y, q50, q90, valid, scale, peak):
    if not valid.any():
        return {'support': 0}
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('invalid evaluation scale')
    peak_mask = ((y >= peak) & (y > 0))[valid]
    scale = np.broadcast_to(scale, y.shape)[valid]
    actual, median = y[valid], q50[valid]
    high = None if q90 is None else q90[valid]
    if not np.isfinite(actual).all() or not np.isfinite(median).all():
        raise ValueError('nonfinite values on scored cells')
    abs_error = np.abs(actual - median)
    normalized_abs = abs_error / scale
    mean = lambda x: float(np.mean(x, dtype=np.float64))
    result = dict(support=len(actual), nmae=mean(normalized_abs), mae=mean(abs_error),
                  median_bias=mean(median - actual), peak_support=int(peak_mask.sum()),
                  peak_nmae=mean(normalized_abs[peak_mask]) if peak_mask.any() else None,
                  peak_mae=mean(abs_error[peak_mask]) if peak_mask.any() else None)
    if high is not None:
        if not np.isfinite(high).all() or np.any(high < median):
            raise ValueError('nonfinite or crossing Q90 on scored cells')
        residual = actual - high
        exc = np.maximum(residual, 0)
        result.update(q90_coverage=mean(residual <= 0), q90_width=mean(high - median),
                      q90_pinball=mean(np.maximum(.9 * residual, -.1 * residual) / scale),
                      q90_exceedance=mean(exc / scale), q90_exceedance_raw=mean(exc))
    return result


def mean_fields(rows, field):
    members = [row.get(field) for row in rows]
    return float(np.mean(members)) if members and all(x is not None for x in members) else None


def score(y, q50, q90, mask, scale, peak, targets, nodes, *, limits=LIMITS):
    if y.shape != q50.shape or y.shape != mask.shape or (q90 is not None and y.shape != q90.shape):
        raise ValueError('mismatched prediction or support shape')
    if y.shape[2] != len(targets) or len(targets) != 13 or scale.shape != y.shape[1:]:
        raise ValueError('unexpected CNET entity or target axes')
    detail = {}
    scopes = dict(total=slice(None), node=slice(0, len(nodes)), workload=slice(len(nodes), None))
    for i, target in enumerate(targets):
        def at(s):
            return summarize(y[:, s, i], q50[:, s, i], None if q90 is None else q90[:, s, i],
                             mask[:, s, i], scale[s, i], peak[i])

        row = {**target, **{scope: at(s) for scope, s in scopes.items()}}
        if target['family'] in ('resource', 'drop'):
            row['by_node'] = {name: at(slice(n, n+1)) for n, name in enumerate(nodes)}
        detail[target['name']] = row

    traffic = [row for row in detail.values() if row['family'] == 'traffic']
    drop = [row['total'] for row in detail.values() if row['family'] == 'drop']
    cp, ws = (detail[name]['total'] for name in ('agent_cpu:avg15', 'agent_wss:max15'))
    work = [detail[n]['workload'] for n in ('workload_cpu:avg15', 'workload_wss:avg15')]
    values = (cp['nmae'], ws['nmae'], cp.get('q90_pinball'), ws.get('q90_pinball'),
              cp.get('q90_exceedance'), ws.get('q90_exceedance'),
              mean_fields([row['node'] for row in traffic], 'nmae'),
              mean_fields([row['workload'] for row in traffic], 'nmae'),
              mean_fields([row['total'] for row in traffic], 'peak_nmae'),
              mean_fields(work, 'nmae'), mean_fields(drop, 'nmae'), mean_fields(drop, 'q90_pinball'))
    families = {name: mean_fields([row['total'] for row in detail.values() if row['family'] == name], 'nmae')
                for name in ('traffic', 'resource', 'drop')}
    return dict(**ceilings(values,limits),legacy_macro=float(np.mean(list(families.values()))),
                families=families, targets=detail)
