from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from mamba3_p40 import Mamba3MIMO, Mamba3SISO, SISOState


def map_cache(fn, *caches):
    if isinstance(caches[0], SISOState):
        return SISOState(*(fn(*fields) for fields in zip(*caches, strict=True)))
    return tuple(map_cache(fn, *layer) for layer in zip(*caches, strict=True))


class State(NamedTuple):
    siso: SISOState | tuple[SISOState, ...] | None
    ngram: torch.Tensor
    gap: torch.Tensor

    def detach(self):
        cache = None if self.siso is None else map_cache(torch.Tensor.detach, self.siso)
        return State(cache, self.ngram.detach(), self.gap)


class Forecast(nn.Module):
    def __init__(self, meta, width=24, memory=16, chunk=16, ngram=True, graph=True, baseline=False,
                 backend='torch', step_backend='torch', gap_limit=15, mixer_config=None, layers=1,
                 time_aware=False, packing=False):
        super().__init__()
        self.nodes = len(meta['nodes'])
        self.entities = self.nodes + len(meta['workloads'])
        self.targets = len(meta['targets'])
        self.width = width
        self.gap_limit = gap_limit
        self.time_aware = time_aware
        self.packing = packing
        if type(layers) is not int or layers not in (1, 2) or (baseline and (time_aware or layers != 1)):
            raise ValueError('expected one or two Mamba layers, or the single-layer legacy baseline')
        if packing and not time_aware:
            raise ValueError('packing requires timestamp-aware state')
        self.fast = nn.Linear(meta['fast_width'], width)
        self.work = nn.Linear(meta['workload_width'], width)
        self.clock = nn.Linear(4, width, bias=False)
        self.kind = nn.Parameter(torch.zeros(2, width))
        self.norm = nn.RMSNorm(width)
        mixer_options = dict(d_state=memory, headdim=8, chunk_size=chunk, chunk_order='batched',
                             chunk_backend=backend, step_backend=step_backend, query_tile=4)
        mixer_options.update(mixer_config or {})
        rank = mixer_options.pop('rank', None)
        mixer_class = Mamba3SISO if rank is None else Mamba3MIMO
        if rank is not None:
            mixer_options['rank'] = rank
        self.mixer = None if baseline else mixer_class(width, **mixer_options)
        self.local = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width)) if ngram or baseline else None
        self.local_gate = nn.Parameter(torch.tensor(-2.0)) if self.local is not None else None
        self.from_work = nn.Linear(width, width, bias=False) if graph else None
        self.from_node = nn.Linear(width, width, bias=False) if graph else None
        self.graph_gate = nn.Parameter(torch.tensor(-2.0)) if graph else None
        self.branch = nn.ModuleList(nn.Linear(size, width, bias=False) for size in meta['branch_widths'])
        self.context_gate = nn.Parameter(torch.full((len(self.branch),), -2.0))
        self.readout = nn.RMSNorm(width)
        self.head = nn.Linear(width, 2 * self.targets)
        with torch.no_grad():
            self.head.weight.mul_(0.05)
            self.head.bias.zero_()
            self.head.bias[self.targets:] = -2
        self.second_mixer = mixer_class(width, **mixer_options) if layers == 2 else None

    def initial(self, batch):
        lanes = batch * self.entities
        place = self.kind.device
        siso = None if self.mixer is None else self.mixer.initial_state(lanes)
        if self.second_mixer is not None:
            siso = (siso, self.second_mixer.initial_state(lanes))
        origin = torch.full((lanes,), -1 if self.time_aware else 0, dtype=torch.long, device=place)
        return State(siso, self.kind.new_zeros((lanes, 2, self.width)),
                     origin)

    def _causal(self, projected, history):
        if self.local is None:
            return 0, history
        sequence = torch.cat((history, projected), dim=1)
        span = torch.cat((sequence[:, :-2], sequence[:, 1:-1], sequence[:, 2:]), dim=-1)
        return self.local(span) * self.local_gate.sigmoid(), sequence[:, -2:]

    @staticmethod
    def _lane_mask(mask, tensor):
        return mask.reshape((len(mask),) + (1,) * (tensor.ndim - 1))

    def _run_mixers(self, x, cache, step, elapsed=None):
        method = 'step' if step else 'chunk'
        if self.second_mixer is None:
            return getattr(self.mixer, method)(x, cache, elapsed=elapsed)
        first, state1 = getattr(self.mixer, method)(x, cache[0], elapsed=elapsed)
        second, state2 = getattr(self.second_mixer, method)(x + first, cache[1], elapsed=elapsed)
        return first + second, (state1, state2)

    def _mixed(self, x, active, state, fast_step):
        siso, history, gap = state
        result = []
        for current, valid in zip(x.unbind(1), active.unbind(1), strict=True):
            reset = valid & (gap >= self.gap_limit)
            history = history.masked_fill(self._lane_mask(reset, history), 0)
            local, next_history = self._causal(current[:, None], history)
            history = torch.where(self._lane_mask(valid, history), next_history, history)
            encoded = current if self.local is None else current + local[:, 0]
            if siso is not None:
                siso = map_cache(lambda v: v.masked_fill(self._lane_mask(reset, v), 0), siso)
                if fast_step:
                    temporal, next_siso = self._run_mixers(current, siso, True)
                else:
                    temporal, next_siso = self._run_mixers(current[:, None], siso, False)
                    temporal = temporal[:, 0]
                siso = map_cache(lambda before, after: torch.where(self._lane_mask(valid, before), after, before),
                                 siso, next_siso)
                encoded = encoded + temporal
            result.append(encoded.masked_fill(~valid[:, None], 0))
            gap = torch.where(valid, 0, (gap + 1).clamp_max(self.gap_limit))
        return torch.stack(result, dim=1), State(siso, history, gap)

    def _temporal(self, x, active, state, full_lanes, fast_step):
        if fast_step or full_lanes is None:
            return self._mixed(x, active, state, fast_step)
        full, mixed, absent = full_lanes
        next_siso, history, gap = state
        encoded = torch.zeros_like(x)
        gap = gap.index_copy(0, absent, (gap[absent] + x.size(1)).clamp_max(self.gap_limit))
        if len(full):
            keep = (gap[full] < self.gap_limit)
            projected = x[full]
            selected = history[full] * keep[:, None, None]
            local, new_history = self._causal(projected, selected)
            with_local = projected + local
            if next_siso is not None:
                selected = map_cache(lambda v: v[full] * self._lane_mask(keep, v), next_siso)
                temporal, new_siso = self._run_mixers(projected, selected, False)
                with_local = with_local + temporal
                next_siso = map_cache(lambda v, new: v.index_copy(0, full, new), next_siso, new_siso)
            history = history.index_copy(0, full, new_history)
            gap = gap.index_fill(0, full, 0)
            encoded = encoded.index_copy(0, full, with_local)
        if len(mixed):
            selected = None if next_siso is None else map_cache(lambda v: v[mixed], next_siso)
            values, other = self._mixed(x[mixed], active[mixed], State(selected, history[mixed], gap[mixed]), False)
            if next_siso is not None:
                next_siso = map_cache(lambda v, new: v.index_copy(0, mixed, new), next_siso, other.siso)
            history = history.index_copy(0, mixed, other.ngram)
            gap = gap.index_copy(0, mixed, other.gap)
            encoded = encoded.index_copy(0, mixed, values)
        return encoded, State(next_siso, history, gap)

    @staticmethod
    def _minutes(now, previous):
        return torch.where(previous < 0, 60, now - previous).to(torch.float32).div(60)

    def _timed_step(self, x, visibility, state, timestamps):
        cache, history, last = state
        output = []
        for current, valid, now in zip(x.unbind(1), visibility.unbind(1), timestamps.unbind(1), strict=True):
            elapsed = self._minutes(torch.where(valid, now, last), last)
            temporal, updated = self._run_mixers(current, cache, True, elapsed)
            local, next_history = self._causal(current[:, None], history)
            if self.local is not None:
                local = local[:, 0]
                history = torch.where(valid[:, None, None], next_history, history)
            cache = map_cache(lambda old, new: torch.where(self._lane_mask(valid, old), new, old), cache, updated)
            output.append((current + temporal + local).masked_fill(~valid[:, None], 0))
            last = torch.where(valid, now, last)
        return torch.stack(output, dim=1), State(cache, history, last)

    def _timed_packed(self, x, state, timestamps, groups):
        cache, history, last = state
        if not groups:
            return torch.zeros_like(x), state
        lanes, indices, pieces, updates, histories, clocks = [], [], [], [], [], []
        length = x.size(1)
        for lane, tokens in groups:
            if tokens.size(1) == length:
                current, times = x[lane], timestamps[lane]
            else:
                current, times = x[lane[:, None], tokens], timestamps[lane[:, None], tokens]
            previous = torch.cat((last[lane, None], times[:, :-1]), dim=1)
            local, ground = self._causal(current, history[lane])
            temporal, new = self._run_mixers(current, map_cache(lambda v: v[lane], cache), False,
                                             self._minutes(times, previous))
            indices.append((lane[:, None] * length + tokens).flatten())
            pieces.append((current + temporal + local).flatten(0, 1))
            lanes.append(lane)
            updates.append(new)
            histories.append(ground)
            clocks.append(times[:, -1])
        all_lanes = torch.cat(lanes)
        values = torch.zeros_like(x).flatten(0, 1).index_copy(0, torch.cat(indices), torch.cat(pieces))
        next_cache = map_cache(lambda v, *new: v.index_copy(0, all_lanes, torch.cat(new)), cache, *updates)
        return values.reshape_as(x), State(next_cache, history.index_copy(0, all_lanes, torch.cat(histories)),
                                           last.index_copy(0, all_lanes, torch.cat(clocks)))

    def _timed_dense(self, x, visibility, state, timestamps, lanes):
        if lanes is None:
            return self._timed_step(x, visibility, state, timestamps)
        full, mixed, _ = lanes
        tokens = torch.arange(x.size(1), device=x.device).expand(full.numel(), -1)
        encoded, state = self._timed_packed(x, state, timestamps, ((full, tokens),) if len(full) else ())
        if len(mixed):
            cache, history, last = state
            selected = State(map_cache(lambda v: v[mixed], cache), history[mixed], last[mixed])
            part, updated = self._timed_step(x[mixed], visibility[mixed], selected, timestamps[mixed])
            encoded = encoded.index_copy(0, mixed, part)
            state = State(map_cache(lambda v, new: v.index_copy(0, mixed, new), cache, updated.siso),
                          history.index_copy(0, mixed, updated.ngram), last.index_copy(0, mixed, updated.gap))
        return encoded, state

    def forward(self, batch, scale, state=None, *, score=True, fast_step=False):
        active = batch['active']
        b, length, entities = active.shape
        if state is None:
            state = self.initial(b)
        fast = self.fast(batch['fine']) + self.kind[0]
        work = self.work(batch['work']) + self.kind[1]
        x = self.norm(torch.cat((fast, work), dim=2) + self.clock(batch['clock'])[:, :, None])
        x = x.transpose(1, 2).reshape(b * entities, length, self.width)
        visibility = active.transpose(1, 2).reshape(b * entities, length)
        if self.time_aware:
            timestamps = batch['timestamp'][:, None].expand(b, entities, length).reshape(b * entities, length)
            groups = batch.get('packed_lanes') if self.packing and not fast_step else None
            if groups is None:
                x, state = self._timed_dense(x, visibility, state, timestamps,
                                             None if fast_step else batch.get('full_lanes'))
            else:
                x, state = self._timed_packed(x, state, timestamps, groups)
        else:
            x, state = self._temporal(x, visibility, state, batch.get('full_lanes'), fast_step)
        if not score:
            return None, state
        x = x.reshape(b, entities, length, self.width).transpose(1, 2)
        physical, workload = x.split((self.nodes, entities - self.nodes), dim=2)
        if self.from_work is not None:
            relation = batch['edges'] * active[:, :, self.nodes:, None] * active[:, :, None, :self.nodes]
            to_node = relation.transpose(-2, -1) @ self.from_work(workload)
            to_node = to_node / relation.sum(-2).clamp_min(1).unsqueeze(-1)
            to_work = relation @ self.from_node(physical)
            gate = self.graph_gate.sigmoid()
            x = x + gate * torch.cat((to_node, to_work), dim=2)
        context = 0
        for projection, features, gate in zip(self.branch, batch['branches'], self.context_gate.sigmoid(), strict=True):
            context = context + projection(features) * gate
        physical_ctx, global_ctx = context.split((self.nodes, 1), dim=2)
        work_ctx = torch.zeros_like(workload)
        x = x + torch.cat((physical_ctx, work_ctx), dim=2) + global_ctx
        delta, spread = self.head(self.readout(x)).chunk(2, dim=-1)
        anchor = torch.log1p(batch['anchors'][..., 2].clamp_min(0) / scale)
        median = (anchor + delta).clamp_min(0)
        upper = median + F.softplus(spread)
        return (median, upper), state
