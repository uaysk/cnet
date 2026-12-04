"""Optional fixed-batch CUDA Graph for stateful inference."""

import torch

from .siso import Mamba3SISO, SISOState


def capture_cuda(call, device):
    """Warm up on a side stream and capture a call using persistent inputs."""
    with torch.cuda.device(device):
        current = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(3):
                call()
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            output = call()
    return graph, output


class GraphedStep:
    """Owns one cache and replays on the CUDA stream on which it was created."""

    @torch.no_grad()
    def __init__(self, model: Mamba3SISO, batch: int, *, timed=False):
        device = model.in_proj.weight.device
        if model.training or device.type != "cuda":
            raise ValueError("CUDA Graph requires an FP32 CUDA model in eval mode")
        self.model = model
        self.device = device
        self.state = model.initial_state(batch)
        self.token = torch.zeros((batch, model.d_model), dtype=torch.float32, device=device)
        self.elapsed = self.token.new_ones(batch) if timed else None
        self.stream = torch.cuda.current_stream(device)
        def advance():
            output, new_state = model.step(self.token, self.state, elapsed=self.elapsed)
            for current, update in zip(self.state, new_state, strict=True):
                current.copy_(update)
            return output

        self.graph, self.output = capture_cuda(advance, device)
        self.reset()

    def _check_stream(self):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use the CUDA stream that created this graph")

    @torch.no_grad()
    def reset(self, state: SISOState | None = None):
        self._check_stream()
        source = self.model._validate(self.token, state, 2)
        for dest, value in zip(self.state, source, strict=True):
            dest.copy_(value)

    @torch.no_grad()
    def snapshot(self) -> SISOState:
        self._check_stream()
        return SISOState(*(value.clone() for value in self.state))

    @torch.no_grad()
    def __call__(self, token: torch.Tensor, *, elapsed=None) -> torch.Tensor:
        self._check_stream()
        if self.model.training:
            raise ValueError("CUDA Graph requires the model to remain in eval mode")
        self.model._validate(token, self.state, 2)
        if (self.elapsed is None) != (elapsed is None):
            raise ValueError("provide elapsed minutes only for a timed graph")
        if self.elapsed is not None:
            self.elapsed.copy_(self.model._elapsed(token, elapsed))
        self.token.copy_(token)
        self.graph.replay()
        return self.output.clone()


class GraphedChunk:
    """Capture fixed-size prefill with an explicit, replaceable initial cache."""

    @torch.no_grad()
    def __init__(self, model: Mamba3SISO, batch: int, length: int, *, timed=False):
        device = model.in_proj.weight.device
        if model.training or device.type != "cuda" or length < 1:
            raise ValueError("CUDA Graph requires an eval-mode CUDA model and a nonempty chunk")
        self.model = model
        self.device = device
        self.stream = torch.cuda.current_stream(device)
        self.tokens = torch.zeros((batch, length, model.d_model), dtype=torch.float32, device=device)
        self.elapsed = self.tokens.new_ones(batch, length) if timed else None
        self.cache = model.initial_state(batch)
        self.graph, (self.output, self.final) = capture_cuda(
            lambda: model.chunk(self.tokens, self.cache, elapsed=self.elapsed), device)

    @torch.no_grad()
    def __call__(self, tokens: torch.Tensor, initial: SISOState | None = None, *, elapsed=None):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("use the CUDA stream that created this graph")
        if self.model.training or tokens.shape != self.tokens.shape:
            raise ValueError("model mode and chunk shape must match the graph")
        self.model._validate(tokens, initial if initial is not None else self.cache, 3)
        if (self.elapsed is None) != (elapsed is None):
            raise ValueError("provide elapsed minutes only for a timed graph")
        if self.elapsed is not None:
            self.elapsed.copy_(self.model._elapsed(tokens, elapsed))
        self.tokens.copy_(tokens)
        if initial is None:
            for value in self.cache:
                value.zero_()
        else:
            for current, source in zip(self.cache, initial, strict=True):
                current.copy_(source)
        self.graph.replay()
        return self.output.clone(), SISOState(*(value.clone() for value in self.final))
