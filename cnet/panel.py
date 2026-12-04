import json
from pathlib import Path

import numpy as np
import torch


class Panel:
    def __init__(self, root, device, *, timestamps=False, packing=False, forecast_anchors=None):
        root = Path(root)
        self.meta = json.loads((root / 'manifest.json').read_text())
        self.device = device
        self.packing = packing

        def load(name):
            return np.load(root / f'{name}.npy', allow_pickle=False)

        def tensor(array):
            return torch.as_tensor(array, device=device)

        self.fast = tensor(load('fine'))
        self.work = tensor(load('work'))
        self.edges = tensor(load('edges'))
        self.active_cpu = load('active')
        self.active = tensor(self.active_cpu)
        self.right = tensor(load('right'))
        self.branches = tuple(tensor(load(f'branch-{i}')).flatten(2) for i in range(len(self.meta['branch_widths'])))
        clock = load('clock')
        self.timestamps = None
        if timestamps:
            if not np.issubdtype(clock.dtype, np.integer) or np.any(np.diff(clock) <= 0):
                raise ValueError('expected strictly increasing integer UTC observation seconds')
            self.timestamps = tensor(clock.astype('i8', copy=False))
        minute = clock / 60
        day = 2 * np.pi * minute / 1440
        week = 2 * np.pi * minute / (7 * 1440)
        self.clock = tensor(np.stack((np.sin(day), np.cos(day), np.sin(week), np.cos(week)), axis=-1).astype('f4'))
        self.folds = {}
        def locate(ids):
            locations = np.full(len(clock), -1, dtype='i8')
            locations[ids] = np.arange(len(ids))
            return tensor(locations)

        if forecast_anchors is None:
            for name in ('train', 'validation', 'test'):
                path = root / f'{name}.npz'
                if path.exists():
                    with np.load(path, allow_pickle=False) as rows:
                        ids = rows['ids']
                        self.folds[name] = dict(ids=ids, lookup=locate(ids), target=tensor(rows['target']),
                                                mask=tensor(rows['mask']), anchors=tensor(rows['anchors']))
        else:
            ids, anchors = forecast_anchors
            if (ids.ndim != 1 or len(ids) < 1 or ids[0] < 0 or ids[-1] >= len(clock)
                    or np.any(np.diff(ids) <= 0) or anchors.shape != (len(ids), self.active.shape[-1], len(self.meta['targets']), 3)):
                raise ValueError('invalid issue-only anchor stream shape or chronology')
            self.folds['validation'] = dict(ids=ids, lookup=locate(ids), anchors=tensor(anchors))
        self.scale = tensor(load('target-scale'))
        self.peak = load('peak-threshold')
        self.support = self.folds['train']['mask'].sum((0, 1)).cpu().numpy() if 'train' in self.folds else None

    def refit(self):
        a, b = (self.folds[key] for key in ('train', 'validation'))
        ids = np.concatenate((a['ids'], b['ids']))
        if np.any(np.diff(ids) <= 0):
            raise ValueError('refit folds overlap or are out of order')
        mapping = np.full(len(self.clock), -1, dtype='i8')
        mapping[ids] = np.arange(len(ids))
        self.folds['refit'] = dict(ids=ids, lookup=torch.as_tensor(mapping, device=self.device),
                                 **{key: torch.cat((a[key], b[key])) for key in ('target', 'mask', 'anchors')})

    def windows(self, fold, span):
        ids = self.folds[fold]['ids']
        start = ids[0]
        return np.unique((ids - start) // span) * span + start

    def layout_cpu(self, starts, span):
        start = np.asarray(starts, dtype=np.int64)
        raw_index = start[:, None] + np.arange(span)
        length = len(self.clock)
        good = (raw_index >= 0) & (raw_index < length)
        index = raw_index.clip(0, length - 1)
        cpu_active = self.active_cpu[index] & good[..., None]
        flat_active = cpu_active.transpose(0, 2, 1).reshape(-1, span)
        full = flat_active.all(1)
        observed = flat_active.any(1)
        layout = (index, good, np.flatnonzero(full), np.flatnonzero(observed & ~full), np.flatnonzero(~observed))
        if not self.packing:
            return layout
        # Row-major nonzero lists observations in chronological order within each lane.
        counts = flat_active.sum(1)
        groups = []
        for count in np.unique(counts[counts > 0]):
            lanes = np.flatnonzero(counts == count)
            tokens = np.nonzero(flat_active[lanes])[1].reshape(len(lanes), count)
            groups.append((lanes, tokens))
        return (*layout, *(array for group in groups for array in group))

    def prefetch_layouts(self, requests):
        groups = [self.layout_cpu(starts, length) for starts, length in requests]
        arrays = [array for group in groups for array in group]
        size = [array.size for array in arrays]
        buffer = torch.as_tensor(np.concatenate([arr.ravel() for arr in arrays]), device=self.device)
        slices = buffer.split(size)
        layouts = [tensor.reshape(array.shape).to(torch.bool if array.dtype == bool else torch.long)
                   for tensor, array in zip(slices, arrays, strict=True)]
        cursor = 0
        prepared = []
        for group in groups:
            prepared.append(tuple(layouts[cursor:cursor + len(group)]))
            cursor += len(group)
        return prepared

    def batch(self, starts, span, fold=None, layout=None):
        if layout is None:
            if self.packing:
                layout = self.prefetch_layouts([(starts, span)])[0]
            else:
                layout = tuple(torch.as_tensor(array, device=self.device) for array in self.layout_cpu(starts, span))
        i, valid_time, full, mixed, absent, *packed = layout
        batch = dict(fine=self.fast[i], work=self.work[i], clock=self.clock[i], active=self.active[i] & valid_time[..., None],
                     full_lanes=(full, mixed, absent))
        if self.timestamps is not None:
            batch['timestamp'] = self.timestamps[i]
        if self.packing:
            batch['packed_lanes'] = tuple(zip(packed[::2], packed[1::2], strict=True))
        if fold is not None:
            rows = self.folds[fold]
            location = rows['lookup'][i]
            available = (location >= 0) & valid_time
            j = location.clamp_min(0)
            indices = self.right[i]
            batch.update(edges=self.edges[i], anchors=rows['anchors'][j],
                         branches=tuple(frames[indices[..., k].clamp_min(0)] * (indices[..., k] >= 0)[..., None, None]
                                        for k, frames in enumerate(self.branches)))
            if 'mask' in rows:
                batch.update(mask=rows['mask'][j] & available[..., None, None], target=rows['target'][j])
        return batch
