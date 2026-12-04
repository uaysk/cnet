"""Adopted CNET forecast head and stateful training recipe."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import Forecast, State


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


class CnetForecast(Forecast):
    def __init__(self, meta, recipe, step_backend='torch'):
        size = recipe['width']
        order = recipe['ngram_order']
        super().__init__(meta, width=size, memory=recipe['memory'], chunk=recipe['chunk'],
                         graph=recipe['graph'], ngram=order > 0, step_backend=step_backend,
                         mixer_config=recipe.get('mixer'), layers=recipe.get('layers', 1),
                         time_aware=recipe.get('time_aware', False), packing=recipe.get('packing', False))
        self.order = order or 3
        if order and order != 3:
            self.local = nn.Sequential(nn.Linear(order * size, size), nn.SiLU(), nn.Linear(size, size))
        self.traffic = tuple(i for i, item in enumerate(meta['targets']) if item['family'] == 'traffic')
        self.blend = float(recipe['traffic_blend'])
        self.delivery_only = recipe.get('traffic_delivery_only', False)

    def initial(self, batch):
        siso, recent, gap = super().initial(batch)
        if self.order == 3:
            return State(siso, recent, gap)
        history = recent.new_zeros((batch * self.entities, self.order - 1, self.width))
        return State(siso, history, gap)

    def _causal(self, projected, history):
        if self.local is None:
            return 0, history
        sequence = torch.cat((history, projected), dim=1)
        length = projected.size(1)
        pieces = (sequence[:, i:i + length] for i in range(self.order))
        return self.local(torch.cat(tuple(pieces), dim=-1)) * self.local_gate.sigmoid(), sequence[:, -(self.order - 1):]

    def forward(self, batch, scale, state=None, *, score=True, fast_step=False):
        predictions, new = super().forward(batch, scale, state, score=score, fast_step=fast_step)
        if predictions is None or self.blend == 1. or (self.training and self.delivery_only):
            return predictions, new
        center, upper = predictions
        anchor = batch['anchors'][..., 2][..., self.traffic].clamp_min(0) / scale[..., self.traffic]
        model = torch.expm1(center[..., self.traffic].clamp(max=19))
        mixed = torch.log1p(torch.lerp(anchor, model, self.blend))
        traffic = torch.tensor(self.traffic, device=center.device)
        adjustment = torch.zeros_like(center).index_copy(-1, traffic, mixed - center[..., self.traffic])
        central = center + adjustment
        upper = torch.maximum(upper, central) if self.delivery_only else upper + adjustment
        return (central, upper), new


def loss_on_batch(predictions, batch, panel, weights, true_q50, q90_weight=.35, huber_beta=.25):
    center, upper = predictions
    mask = batch['mask']
    transformed = torch.log1p(batch['target'].clamp_min(0) / panel.scale)
    desired = torch.where(mask, transformed, 0)
    if true_q50:
        point = .5 * (center - desired).abs()
    else:
        point = F.smooth_l1_loss(center, desired, reduction='none', beta=huber_beta)
    residual = desired - upper
    upper_loss = torch.maximum(residual * .9, residual * -.1)
    dims = (0, 1, 2)
    counted = mask.sum(dims)
    per_target = ((point + q90_weight * upper_loss) * mask).sum(dims) / counted.clamp_min(1)
    return (per_target * weights).sum() / (weights * (counted > 0)).sum().clamp_min(.001)


def episode_batches(offsets, span, microbatch, chunks, rng):
    if chunks == 1:
        return [(np.asarray(start),) for start in batches(rng.permutation(offsets), microbatch)]
    traces = np.split(offsets, np.flatnonzero(np.diff(offsets) != span) + 1)
    length_groups = {}
    for trace in traces:
        for episode in batches(trace, chunks):
            length_groups.setdefault(len(episode), []).append(episode)
    prepared = []
    for cohort in length_groups.values():
        for records in batches(rng.permutation(len(cohort)), microbatch):
            windows = np.stack([cohort[i] for i in records], axis=1)
            prepared.append(tuple(windows))
    return [prepared[i] for i in rng.permutation(len(prepared))]


def pass_training(model, optimizer, panel, offsets, fold, recipe, weights, clock, rng):
    model.train()
    burn, span = recipe['burn'], recipe['span']
    carry = recipe.get('state_carry_chunks', recipe['tbptt_chunks'])
    gradient = recipe.get('gradient_chunks', 1)
    if (type(carry) is not int or type(gradient) is not int or not 1 <= gradient <= carry):
        raise ValueError('expected 1 <= gradient_chunks <= state_carry_chunks')
    runs = episode_batches(offsets, span, recipe['microbatch'], carry, rng)
    # Adjacent labeled windows use a single forward/backward so both layers and
    # all recurrent cache fields stay in the autograd graph across the boundary.
    work = [tuple((part[0], span * len(part)) for part in batches(run, gradient)) for run in runs]
    requests = []
    for episode in work:
        requests.append((episode[0][0] - burn, burn))
        requests.extend(episode)
    started = clock()
    layouts = iter(panel.prefetch_layouts(requests))
    steps = []
    labels = []
    q90_weight = recipe.get('q90_weight', .35)
    huber_beta = recipe.get('huber_beta', .25)
    clip_norm = recipe.get('clip_norm', 2.)
    for episode in work:
        warm = panel.batch(episode[0][0] - burn, burn, layout=next(layouts))
        with torch.no_grad():
            _, history = model(warm, panel.scale, score=False)
        for starts, length in episode:
            labeled = panel.batch(starts, length, fold, layout=next(layouts))
            optimizer.zero_grad(set_to_none=True)
            result, history = model(labeled, panel.scale, history.detach())
            objective = loss_on_batch(result, labeled, panel, weights, recipe['true_q50'], q90_weight, huber_beta)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
            optimizer.step()
            steps.append(objective.detach())
            labels.append(labeled['mask'].sum())
    elapsed = clock() - started
    count = int(torch.stack(labels).sum())
    return dict(updates=len(steps), labels=count, training_seconds=elapsed, labels_per_second=count / elapsed,
                recurrent_episodes=len(work),
                training_loss=torch.stack(steps).mean().item())
