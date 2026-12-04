"""Train, calibrate, and evaluate the public fixture with the adopted CNET model core."""

from itertools import chain
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import baselines
from .calibration import apply_q90, fit_q90
from .fit import CnetForecast, pass_training
from .panel import Panel
from .scoring import score as production_score
from .synthetic import generate

RECIPE = dict(
    width=24, memory=16, chunk=16, span=16, burn=32, microbatch=4, lr=.0012,
    ngram_order=0, graph=True, traffic_blend=1., true_q50=False, tbptt_chunks=1,
)


def write_json(path, value):
    draft = path.with_suffix(path.suffix + '.tmp')
    draft.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    draft.replace(path)


def read_fold(panel_dir, split):
    with np.load(panel_dir / f'{split}.npz', allow_pickle=False) as archive:
        return {name: archive[name] for name in ('ids', 'target', 'mask', 'baseline')}


@torch.inference_mode()
def predict(model, panel, rows, fold, *, burn=32, chunk=16):
    model.eval()
    _, state = model(panel.batch([int(rows[0]) - burn], burn), panel.scale, score=False)
    output = []
    for start in range(0, len(rows), chunk):
        length = min(chunk, len(rows) - start)
        batch = panel.batch([int(rows[start])], length, fold)
        (median, upper), state = model(batch, panel.scale, state)
        output.append(torch.stack((median, upper), dim=-1)[0])
    quantiles = torch.expm1(torch.cat(output).clamp(max=19)) * panel.scale[..., None]
    return tuple(quantiles[..., i].cpu().numpy() for i in range(2))


def errors(actual, predictions, valid):
    error = actual[valid].astype(np.float64) - predictions[valid]
    if error.size == 0:
        return None
    mse = float(np.mean(error * error, dtype=np.float64))
    return dict(mae=float(np.mean(np.abs(error), dtype=np.float64)), mse=mse, rmse=mse**.5)


def run(output, *, dataset=None, epochs=2, seed=19, device='cpu'):
    if epochs < 1:
        raise ValueError('expected at least one epoch')
    if device == 'cuda' and torch.cuda.get_device_capability() != (6, 1):
        raise ValueError('the CUDA validation profile requires an SM61 GPU')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    panel_dir = Path(dataset) if dataset is not None else output / 'panel'
    if dataset is None:
        generate(panel_dir, seed=seed)
    panel = Panel(panel_dir, torch.device(device))
    rng = np.random.default_rng(seed)
    recipe = RECIPE.copy()
    model = CnetForecast(panel.meta, recipe).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=.01)
    weights = torch.ones(len(panel.meta['targets']), device=device)
    starts = panel.windows('train', recipe['span'])
    starts = starts[(starts >= recipe['burn']) &
                    (starts + recipe['span'] <= panel.folds['train']['ids'][-1] + 1)]
    if not len(starts):
        raise ValueError('the training window is shorter than the required burn-in')
    history = [pass_training(model, optimizer, panel, starts, 'train', recipe, weights, monotonic, rng)
               for _ in range(epochs)]

    calibration = read_fold(panel_dir, 'validation')
    _, raw = predict(model, panel, calibration['ids'], 'validation')
    offset = fit_q90(calibration['target'], raw, calibration['mask'])
    winners = baselines.choose(calibration['target'], calibration['mask'], calibration['baseline'])
    test = read_fold(panel_dir, 'test')
    q50, q90_raw = predict(model, panel, test['ids'], 'test')
    q90 = apply_q90(q50, q90_raw, offset)
    best = baselines.select(test['baseline'], winners)
    actual, supported = test['target'], test['mask']
    targets = panel.meta['targets']
    native = production_score(actual, q50, q90, supported, panel.scale.cpu().numpy(),
                              panel.peak, targets, panel.meta['nodes'])
    by_target = []
    for j, target in enumerate(targets):
        real, median, high, non_ml, valid = (array[..., j] for array in (actual, q50, q90, best, supported))
        ml = errors(real, median, valid)
        benchmark = errors(real, non_ml, valid)
        by_target.append(dict(**target, support=int(valid.sum()), q50=ml, best_non_ml={
            'name': baselines.METHODS[winners[j]], 'score': benchmark,
            'mae_difference': ml['mae'] - benchmark['mae'] if ml is not None else None,
        }, q90_exceedance=float(np.mean(real[valid] > high[valid])) if valid.any() else None))

    evidence = dict(dataset='synthetic' if dataset is None else 'user-provided',
                    train=history, metrics=by_target, acceptance=native,
                    serving_action='retain', deployment_enabled=False)
    write_json(output / 'evaluation.json', evidence)
    torch.save(dict(state=model.state_dict(), recipe=recipe, offset=offset.tolist(),
                    seed=seed, meta=panel.meta), output / 'weights.pt')

    clock = np.load(panel_dir / 'clock.npy', allow_pickle=False)
    entities = list(chain(panel.meta['nodes'], panel.meta['workloads']))
    rows = []
    for i, index in enumerate(test['ids']):
        for e, entity in enumerate(entities):
            for j, target in enumerate(targets):
                rows.append(dict(entity=entity, target=target['name'], origin=int(clock[index]),
                                 target_epoch=int(clock[index] + target['horizon'] * 60),
                                 unit=target['unit'], q50=float(q50[i,e,j]), q90_raw=float(q90_raw[i,e,j]),
                                 q90=float(q90[i,e,j]), best_non_ml=float(best[i,e,j]),
                                 baseline=baselines.METHODS[winners[j]],
                                 actual=float(actual[i,e,j]) if supported[i,e,j] else None))
    write_json(output / 'forecasts.json', rows)
    return evidence
