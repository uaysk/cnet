"""Opt-in batched CNET streaming with a resident state table and full-step graphs."""

from dataclasses import dataclass

import torch

from mamba3_p40 import SISOState
from mamba3_p40.graph import capture_cuda

from .cnet import CNetStream, EntityState, encode


@dataclass
class CapturedBatch:
    graph: torch.cuda.CUDAGraph
    features: torch.Tensor
    slots: torch.Tensor
    reset: torch.Tensor
    output: torch.Tensor


class ResidentSteps:
    """Owns stable slots on one device. Each call owns its returned predictions."""

    def __init__(self, model, capacity, graph_batch=None, direct_slots=False):
        self.model, self.capacity, self.graph_batch = model, capacity, graph_batch
        self.device = model.input_proj.weight.device
        if graph_batch is not None and (self.device.type != "cuda" or not 0 < graph_batch <= capacity):
            raise ValueError("graph_batch requires CUDA and must fit within capacity")
        self.state = model.mixer.initial_state(capacity + (graph_batch or 0))
        self.stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        self.captured = None
        self.direct_slots = direct_slots
        self.direct_graph = None

    def _check_stream(self):
        if self.stream is not None and torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use the stream that owns this state table")

    def row(self, index):
        return SISOState(*(value[index:index + 1] for value in self.state))

    def _advance(self, features, slots, reset=None):
        state = SISOState(*(value.index_select(0, slots) for value in self.state))
        if reset is not None:
            for value in state:
                value.masked_fill_(reset.reshape(-1, *([1] * (value.ndim - 1))), 0)
        output, next_state = self.model.step_matrix(features, state)
        for table, update in zip(self.state, next_state, strict=True):
            table.index_copy_(0, slots, update)
        return output

    @torch.no_grad()
    def _graph(self):
        batch = self.graph_batch
        features = torch.zeros((batch, self.model.input_proj.in_features), device=self.device, dtype=torch.float32)
        slots = torch.arange(self.capacity, self.capacity + batch, device=self.device)
        reset = torch.ones(batch, device=self.device, dtype=torch.bool)
        graph, output = capture_cuda(lambda: self._advance(features, slots, reset), self.device)
        return CapturedBatch(graph, features, slots, reset, output)

    def _advance_direct(self, features, state):
        output, updated = self.model.step_matrix(features, state)
        for current, update in zip(state, updated, strict=True):
            current.copy_(update)
        return output

    def _run_direct(self, features, slots):
        first, end = slots[0], slots[-1] + 1
        state = SISOState(*(value[first:end] for value in self.state))
        if self.graph_batch is None:
            return self._advance_direct(features.to(self.device), state)
        if self.direct_graph is None:
            saved = SISOState(*(value.clone() for value in state))
            static = torch.zeros((len(slots), features.size(1)), device=self.device, dtype=features.dtype)
            try:
                graph, output = capture_cuda(lambda: self._advance_direct(static, state), self.device)
            finally:
                for current, previous in zip(state, saved, strict=True):
                    current.copy_(previous)
            self.direct_graph = first, graph, static, output
        _, graph, static, output = self.direct_graph
        static.copy_(features)
        graph.replay()
        return output.clone()

    @torch.no_grad()
    def __call__(self, features, slots, reset):
        self._check_stream()
        if self.model.training:
            raise ValueError("resident inference requires eval mode")
        if (self.direct_slots and len(slots) > 0 and not any(reset)
                and all(slot == slots[0] + i for i, slot in enumerate(slots))
                and (self.graph_batch is None or (len(slots) == self.graph_batch
                     and (self.direct_graph is None or self.direct_graph[0] == slots[0])))):
            return self._run_direct(features, slots)
        if self.graph_batch is None:
            indexes = torch.tensor(slots, device=self.device, dtype=torch.long)
            reset = torch.tensor(reset, device=self.device, dtype=torch.bool) if any(reset) else None
            return self._advance(features.to(self.device), indexes, reset)

        count = len(slots)
        if count > self.graph_batch:
            raise ValueError("batch exceeds the fixed CUDA Graph batch")
        if self.captured is None:
            self.captured = self._graph()
        capture = self.captured
        pad = self.graph_batch - count
        capture.slots.copy_(torch.tensor([*slots, *range(self.capacity, self.capacity + pad)], dtype=torch.long))
        capture.reset.copy_(torch.tensor([*reset, *([True] * pad)], dtype=torch.bool))
        capture.features[:count].copy_(features)
        if pad:
            capture.features[count:].zero_()
        capture.graph.replay()
        return capture.output[:count].clone()


class BatchedCNetStream(CNetStream):
    """Process one timestamp-ordered observation per entity in each batch."""

    def __init__(self, model, checkpoint_id, *, capacity=None, graph_batch=None, direct_slots=False, **time_policy):
        super().__init__(model, checkpoint_id, **time_policy)
        if capacity is None and graph_batch is not None:
            raise ValueError("a graph requires resident state capacity")
        if capacity is not None and (type(capacity) is not int or capacity < 1):
            raise ValueError("capacity must be a positive integer")
        self.runner = None if capacity is None else ResidentSteps(model, capacity, graph_batch, direct_slots)
        self._slots = {}
        self._free = list(range((capacity or 0) - 1, -1, -1))

    def reset(self, entity):
        super().reset(entity)
        slot = self._slots.pop(entity, None)
        if slot is not None:
            self._free.append(slot)

    def update(self, entity, timestamp, values, observed):
        return self.update_many([(entity, timestamp, values, observed)])[entity]

    @torch.no_grad()
    def update_many(self, items):
        prepared = []
        unique = set()
        readings, observed, ages, intervals = [], [], [], []
        for item in items:
            entity, timestamp = item[:2]
            values, mask, age, elapsed, seen, previous = self._fields(*item, check_values=False)
            if entity in unique:
                raise ValueError("a microbatch may contain only one observation per entity")
            unique.add(entity)
            prepared.append((entity, timestamp, seen, previous))
            readings.append(values)
            observed.append(mask)
            ages.append(age)
            intervals.append(elapsed)
        if not prepared:
            return {}
        values, masks = torch.stack(readings), torch.stack(observed)
        if not torch.isfinite(values[masks]).all().item():
            raise ValueError("observed values must be finite")
        features = encode(values, masks, torch.tensor(ages, dtype=torch.float32),
                          torch.tensor(intervals, dtype=torch.float32), self.sample_seconds)
        if self.runner is None:
            # Read-first and commit only after a successful batched model call.
            exemplar = self.model.mixer.initial_state(1) if any(x[3] is None for x in prepared) else None
            rows = [exemplar if x[3] is None else x[3].cache for x in prepared]
            state = SISOState(*(torch.cat(component) for component in zip(*rows, strict=True)))
            output, next_state = self.model.step_matrix(features.to(self.model.input_proj.weight.device), state)
            caches = [SISOState(*(t[i:i + 1].clone() for t in next_state)) for i in range(len(prepared))]
        else:
            new = [x[0] for x in prepared if x[0] not in self._slots]
            if len(new) > len(self._free):
                raise ValueError("resident state table is full; reset an entity before reusing a slot")
            allocated = {name: self._free[-1 - index] for index, name in enumerate(new)}
            slots = [self._slots[x[0]] if x[0] in self._slots else allocated[x[0]] for x in prepared]
            output = self.runner(features, slots, [x[3] is None for x in prepared])
            if new:
                del self._free[-len(new):]
                self._slots.update(allocated)
            caches = [self.runner.row(slot) for slot in slots]
        results = {}
        for i, ((entity, timestamp, seen, _), cache) in enumerate(zip(prepared, caches, strict=True)):
            self.entities[entity] = EntityState(timestamp, seen, cache)
            results[entity] = {name: output[i:i + 1, j] for j, name in enumerate(self.model.head_names)}
        return results

    @torch.no_grad()
    def restore(self, path):
        if self.runner is None:
            super().restore(path)
            return
        self.runner._check_stream()
        staged = CNetStream(self.model, self.checkpoint_id, sample_seconds=self.sample_seconds,
                            gap_reset_seconds=self.gap_reset_seconds)
        staged.restore(path)
        if len(staged.entities) > self.runner.capacity:
            raise ValueError("snapshot exceeds resident state capacity")
        records, slots = {}, {}
        for slot, (entity, record) in enumerate(staged.entities.items()):
            row = self.runner.row(slot)
            for dest, value in zip(row, record.cache, strict=True):
                dest.copy_(value)
            records[entity] = EntityState(record.timestamp, record.last_seen, row)
            slots[entity] = slot
        self.entities, self._slots = records, slots
        self._free = list(range(self.runner.capacity - 1, len(slots) - 1, -1))
