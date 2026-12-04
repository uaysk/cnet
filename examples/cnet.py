"""Synthetic CNET-style training and per-entity streaming example."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from mamba3_p40 import Mamba3SISO, SISOState


def encode(values, observed, age_seconds, elapsed_seconds, sample_seconds):
    values = torch.where(observed, values, 0.0)
    age = torch.where(age_seconds >= 0, (age_seconds.clamp_min(0) / sample_seconds).log1p(), -1.0)
    elapsed = (elapsed_seconds / sample_seconds).log1p().unsqueeze(-1)
    return torch.cat((values, observed.to(values.dtype), age, elapsed), dim=-1)


class CNetForecast(nn.Module):
    head_names = ("traffic", "resource", "failure")

    def __init__(self, metrics=3, width=32, *, mixer_options=None):
        super().__init__()
        self.metrics = metrics
        self.input_proj = nn.Linear(3 * metrics + 1, width, dtype=torch.float32)
        self.mixer = Mamba3SISO(width, is_outproj_norm=True, **(mixer_options or {}))
        self.heads = nn.ModuleDict({
            name: nn.Linear(width, 1, dtype=torch.float32) for name in self.head_names
        })
        self._dp4a_projections = {}

    @torch.no_grad()
    def fuse_heads(self):
        """Pack an existing checkpoint's head weights before constructing an optimizer."""
        if isinstance(self.heads, nn.ModuleDict):
            first = self.heads[self.head_names[0]]
            fused = nn.Linear(first.in_features, len(self.head_names),
                              device=first.weight.device, dtype=first.weight.dtype)
            fused.weight.copy_(torch.cat([self.heads[name].weight for name in self.head_names]))
            fused.bias.copy_(torch.cat([self.heads[name].bias for name in self.head_names]))
            self.heads = fused.train(self.training)

    def prepare_dp4a_projections(self, *names, variant="fused4"):
        from mamba3_p40.dp4a import DP4AProjection

        if self.training or any(name not in ("input_proj", "heads") for name in names):
            raise ValueError("select input_proj or fused heads on an eval-mode model")
        if "heads" in names and not isinstance(self.heads, nn.Linear):
            raise ValueError("fuse heads before preparing their DP4A projection")
        self._dp4a_projections = {name: DP4AProjection(getattr(self, name), variant) for name in names}

    def _linear(self, name, x):
        projection = self._dp4a_projections.get(name)
        return getattr(self, name)(x) if projection is None else projection(x)

    def predictions(self, hidden):
        if isinstance(self.heads, nn.Linear):
            return dict(zip(self.head_names, self._linear("heads", hidden).unbind(-1), strict=True))
        return {name: head(hidden).squeeze(-1) for name, head in self.heads.items()}

    def forward(self, encoded):
        hidden = self._linear("input_proj", encoded)
        return self.predictions(hidden + self.mixer(hidden))

    def step(self, encoded, state=None):
        hidden = self._linear("input_proj", encoded)
        output, state = self.mixer.step(hidden, state)
        return self.predictions(hidden + output), state

    def step_matrix(self, encoded, state):
        hidden = self._linear("input_proj", encoded)
        output, state = self.mixer.step(hidden, state)
        hidden = hidden + output
        if isinstance(self.heads, nn.Linear):
            return self._linear("heads", hidden), state
        return torch.cat([self.heads[name](hidden) for name in self.head_names], dim=-1), state


@dataclass
class EntityState:
    timestamp: int
    last_seen: tuple[int | None, ...]
    cache: SISOState


class CNetStream:
    """Serialize calls to this stream and keep the same model checkpoint while it runs."""

    def __init__(self, model, checkpoint_id, *, sample_seconds=60, gap_reset_seconds=600):
        if model.training or not checkpoint_id or not 0 < sample_seconds <= gap_reset_seconds:
            raise ValueError("expected a checkpoint ID, eval model and positive cadence/reset interval")
        self.model = model
        self.checkpoint_id = checkpoint_id
        self.sample_seconds = sample_seconds
        self.gap_reset_seconds = gap_reset_seconds
        self.entities: dict[str, EntityState] = {}

    def reset(self, entity: str):
        self.entities.pop(entity, None)

    def _fields(self, entity, timestamp, values, observed, *, check_values=True):
        if not isinstance(entity, str) or not entity or type(timestamp) is not int or timestamp < 0:
            raise ValueError("expected a nonempty entity ID and a nonnegative integer timestamp")
        if self.model.training:
            raise ValueError("streaming requires the model to remain in eval mode")
        record = self.entities.get(entity)
        elapsed = 0 if record is None else timestamp - record.timestamp
        if record is not None and elapsed <= 0:
            raise ValueError("timestamps must strictly increase within each entity")
        if elapsed > self.gap_reset_seconds:
            record, elapsed = None, 0

        metrics = self.model.metrics
        values = torch.as_tensor(values, dtype=torch.float32, device="cpu")
        observed = torch.as_tensor(observed, device="cpu")
        if values.shape != (metrics,) or observed.shape != (metrics,) or observed.dtype != torch.bool:
            raise ValueError("expected one value and one boolean observation flag per metric")
        if check_values and not torch.isfinite(values[observed]).all().item():
            raise ValueError("observed values must be finite")
        previous = (None,) * metrics if record is None else record.last_seen
        last_seen = tuple(timestamp if present else old for present, old in zip(observed.tolist(), previous, strict=True))
        ages = [-1 if old is None else timestamp - old for old in last_seen]
        return values, observed, ages, elapsed, last_seen, record

    def _prepare(self, entity, timestamp, values, observed):
        values, observed, ages, elapsed, last_seen, record = self._fields(entity, timestamp, values, observed)
        encoded = encode(values, observed, torch.tensor(ages, dtype=torch.float32),
                         torch.tensor(elapsed, dtype=torch.float32), self.sample_seconds)
        return encoded, last_seen, record

    @torch.no_grad()
    def update(self, entity: str, timestamp: int, values, observed):
        encoded, last_seen, record = self._prepare(entity, timestamp, values, observed)
        device = self.model.input_proj.weight.device
        predictions, cache = self.model.step(encoded[None].to(device), None if record is None else record.cache)
        self.entities[entity] = EntityState(timestamp, last_seen, cache)
        return predictions

    def _metadata(self):
        return {
            "version": 1, "model": self.checkpoint_id, "metrics": self.model.metrics,
            "sample_seconds": self.sample_seconds, "gap_reset_seconds": self.gap_reset_seconds,
        }

    def save(self, path):
        """Write an atomic snapshot of cache and time metadata using plain tensors."""
        path = Path(path)
        records = {
            entity: (record.timestamp, record.last_seen, tuple(t.detach().cpu() for t in record.cache))
            for entity, record in self.entities.items()
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
            temporary = Path(file.name)
            try:
                torch.save({"metadata": self._metadata(), "entities": records}, file)
                file.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def restore(self, path):
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        if snapshot["metadata"] != self._metadata():
            raise ValueError("snapshot version, checkpoint or time policy does not match")
        records = {}
        exemplar = self.model.mixer.initial_state(1)
        for entity, (timestamp, last_seen, cache) in snapshot["entities"].items():
            if (not isinstance(entity, str) or not entity or type(timestamp) is not int or timestamp < 0
                    or len(last_seen) != self.model.metrics
                    or any(t is not None and (type(t) is not int or not 0 <= t <= timestamp) for t in last_seen)):
                raise ValueError("invalid snapshot entity or timestamp")
            if len(cache) != len(exemplar) or any(
                not isinstance(value, torch.Tensor) or value.shape != example.shape or value.dtype != torch.float32
                or not torch.isfinite(value).all().item() for value, example in zip(cache, exemplar, strict=True)
            ):
                raise ValueError("invalid snapshot cache")
            state = SISOState(*(value.to(example.device) for value, example in zip(cache, exemplar, strict=True)))
            records[entity] = EntityState(timestamp, tuple(last_seen), state)
        self.entities = records


def synthetic(batch, length, device):
    tick = torch.arange(length + 1, dtype=torch.float32, device=device)[None, :]
    offsets = torch.arange(batch, dtype=torch.float32, device=device)[:, None]
    phase = tick / 5 + offsets / 3
    values = torch.stack((phase.sin(), (0.7 * phase).cos(), (1.3 * phase).sin()), dim=-1)
    observed = torch.rand((batch, length, 3), device=device) > 0.18
    last_seen = torch.where(observed, tick[:, :-1, None], -1).cummax(dim=1).values
    age = torch.where(last_seen >= 0, 60 * (tick[:, :-1, None] - last_seen), -1)
    elapsed = torch.full((batch, length), 60.0, dtype=torch.float32, device=device)
    elapsed[:, 0] = 0
    inputs = encode(values[:, :-1], observed, age, elapsed, 60)
    targets = {
        "traffic": values[:, 1:, 0], "resource": values[:, 1:, 1],
        "failure": (values[:, 1:, 2] > 0.45).float(),
    }
    return inputs, targets


def loss_for(predictions, targets):
    return (F.mse_loss(predictions["traffic"], targets["traffic"])
            + F.mse_loss(predictions["resource"], targets["resource"])
            + F.binary_cross_entropy_with_logits(predictions["failure"], targets["failure"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.manual_seed(401)
    model = CNetForecast().to(args.device)
    inputs, targets = synthetic(4, 96, args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if step == 0 or step == args.steps - 1:
            print(f"training step {step + 1} loss {loss.item():.6f}")
    model.eval()
    stream = CNetStream(model, "synthetic-demo")
    stream.update("node-a", 60, [0.2, 0.5, 0.0], [True, True, False])
    stream.update("node-b", 60, [0.4, 0.2, 0.1], [True, True, True])
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.pt"
        stream.save(path)
        restarted = CNetStream(model, "synthetic-demo")
        restarted.restore(path)
        for entity in ("node-a", "node-b"):
            payload = (entity, 130, [float("nan"), 0.6, 0.1], [False, True, True])
            resumed = restarted.update(*payload)
            uninterrupted = stream.update(*payload)
            for name in resumed:
                torch.testing.assert_close(resumed[name], uninterrupted[name], rtol=0, atol=0)
            values = {name: round(result.item(), 5) for name, result in resumed.items()}
            print(entity, values)


if __name__ == "__main__":
    main()
