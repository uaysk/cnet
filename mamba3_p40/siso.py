"""FP32 Mamba-3 SISO mixer with explicit, differentiable recurrent state."""

# SPDX-License-Identifier: Apache-2.0
# CNET adapts the upstream Mamba-3 algorithms for FP32 execution on Pascal.
# See NOTICE and UPSTREAM-LICENSE for the upstream attribution and terms.

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class SISOState(NamedTuple):
    angle: torch.Tensor
    ssm: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor

    def detach(self) -> "SISOState":
        """Cut gradient flow across a chunk boundary while retaining its state."""
        return SISOState(*(tensor.detach() for tensor in self))


class Mamba3SISO(nn.Module):
    """An upstream-layout mixer for fixed-length batches on CPU or CUDA."""

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 32,
        expand: int = 2,
        headdim: int = 16,
        ngroups: int = 1,
        rope_fraction: float = 0.5,
        is_outproj_norm: bool = False,
        chunk_size: int = 32,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        A_floor: float = 1e-4,
        step_backend: str = "torch",
        chunk_backend: str = "torch",
        chunk_order: str = "sequential",
        chunk_packing: str = "tile",
        dp4a_state_products: bool = False,
        query_tile: int = 2,
        kernel_warps: int = 4,
        device=None,
        _mimo_rank: int = 1,
    ):
        super().__init__()
        dimensions = (d_model, d_state, expand, headdim, ngroups, chunk_size)
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError("model dimensions, group count and chunk size must be positive integers")
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.headdim = headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.A_floor = A_floor
        if self.d_inner % headdim or self.d_inner // headdim % ngroups:
            raise ValueError("expanded width must divide into heads and heads into B/C groups")
        self.nheads = self.d_inner // headdim
        self.num_rope_angles = int(d_state * rope_fraction) // 2
        if rope_fraction not in (0.5, 1.0) or d_state % 2 or self.num_rope_angles == 0:
            raise ValueError("d_state must be even with at least one rotary pair and rope_fraction 0.5 or 1.0")
        if not (0 < dt_min <= dt_max < math.inf and 0 < dt_init_floor < math.inf and 0 < A_floor < math.inf):
            raise ValueError("invalid timestep or decay initialization parameters")
        if step_backend not in ("torch", "triton"):
            raise ValueError("expected torch or triton step backend")
        if chunk_backend not in ("torch", "scan", "tiled", "dp4a-qk", "dp4a-qkv"):
            raise ValueError("expected torch, scan, tiled, dp4a-qk or dp4a-qkv chunk backend")
        if chunk_order not in ("sequential", "batched"):
            raise ValueError("expected sequential or batched SSD chunk order")
        if chunk_packing not in ("tile", "chunk"):
            raise ValueError("expected tile or chunk DP4A packing")
        if query_tile not in (1, 2, 4, 8) or kernel_warps not in (2, 4, 8):
            raise ValueError("query tile must be 1, 2, 4 or 8 and kernel warps 2, 4 or 8")
        if chunk_backend == "scan" and chunk_size > 64:
            raise ValueError("Pascal scan supports chunk sizes up to 64")
        if chunk_backend not in ("torch", "scan") and (chunk_size > 64 or max(d_state, headdim) > 64):
            raise ValueError("Pascal tiled SSD supports chunk, state and head widths up to 64")
        self.step_backend, self.chunk_backend = step_backend, chunk_backend
        self.chunk_order = chunk_order
        self.chunk_packing = chunk_packing
        self.dp4a_state_products = dp4a_state_products
        self.query_tile, self.kernel_warps = query_tile, kernel_warps
        self._dp4a_projections = {}

        factory = {"device": device, "dtype": torch.float32}
        self.rank = _mimo_rank
        group_width = d_state * ngroups * self.rank
        self.projection_sizes = (self.d_inner, self.d_inner, group_width, group_width,
                                 self.nheads, self.nheads, self.nheads, self.num_rope_angles)
        self.in_proj = nn.Linear(d_model, sum(self.projection_sizes), bias=False, **factory)
        dt = torch.empty(self.nheads, **factory).uniform_(math.log(dt_min), math.log(dt_max)).exp()
        dt = dt.clamp_min(dt_init_floor)
        self.dt_bias = nn.Parameter(dt + (-torch.expm1(-dt)).log())
        self.B_bias = nn.Parameter(torch.ones(self.nheads, self.rank, d_state, **factory))
        self.C_bias = nn.Parameter(torch.ones(self.nheads, self.rank, d_state, **factory))
        self.B_norm = nn.RMSNorm(d_state, eps=1e-5, **factory)
        self.C_norm = nn.RMSNorm(d_state, eps=1e-5, **factory)
        self.D = nn.Parameter(torch.ones(self.nheads, **factory))
        self.dt_bias._no_weight_decay = True
        self.D._no_weight_decay = True
        self.norm = nn.RMSNorm(self.d_inner, eps=1e-5, **factory) if is_outproj_norm else None
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **factory)
        positions = torch.arange(chunk_size, device=device)
        self.register_buffer("_lower", positions[:, None] > positions[None, :], persistent=False)

    def _state_shapes(self, batch: int):
        heads = (batch, self.nheads)
        return (
            (*heads, self.num_rope_angles),
            (*heads, self.headdim, self.d_state),
            (*heads, self.d_state),
            (*heads, self.headdim),
        )

    def initial_state(self, batch: int) -> SISOState:
        if type(batch) is not int or batch < 1:
            raise ValueError("batch must be a positive integer")
        device = self.in_proj.weight.device
        return SISOState(*(torch.zeros(shape, dtype=torch.float32, device=device)
                           for shape in self._state_shapes(batch)))

    def _validate(self, u: torch.Tensor, state: SISOState | None, ndim: int) -> SISOState:
        if u.ndim != ndim or u.size(-1) != self.d_model or not all(u.shape[:-1]):
            raise ValueError(f"expected nonempty {ndim}D input of width {self.d_model}")
        weight = self.in_proj.weight
        if u.device != weight.device or u.device.type not in ("cpu", "cuda"):
            raise ValueError("input and model must be on the same CPU or CUDA device")
        if (u.dtype != torch.float32 or weight.dtype != torch.float32
                or torch.is_autocast_enabled(u.device.type)):
            raise ValueError("Mamba3SISO requires FP32 inputs, parameters and disabled autocast")
        if state is None:
            return self.initial_state(u.shape[0])
        if not isinstance(state, SISOState):
            raise TypeError("state must be an SISOState")
        for tensor, shape in zip(state, self._state_shapes(u.shape[0]), strict=True):
            if tensor.shape != shape or tensor.dtype != torch.float32 or tensor.device != u.device:
                raise ValueError("cache shape, dtype or device does not match the mixer and input")
        return state

    def _project(self, u: torch.Tensor, elapsed=None):
        z, v, k, q, dt, a, trap, angle = self._linear("in_proj", u).split(self.projection_sizes, dim=-1)
        head_shape = (*u.shape[:-1], self.nheads, self.headdim)
        group_shape = (*u.shape[:-1], self.rank, self.ngroups, self.d_state)
        k = self.B_norm(k.reshape(group_shape))
        q = self.C_norm(q.reshape(group_shape))
        if self.ngroups != self.nheads:
            repeats = self.nheads // self.ngroups
            k = k.repeat_interleave(repeats, dim=-2, output_size=self.nheads)
            q = q.repeat_interleave(repeats, dim=-2, output_size=self.nheads)
        k = k.transpose(-3, -2) + self.B_bias
        q = q.transpose(-3, -2) + self.C_bias
        k, q = self._rank_layout(k), self._rank_layout(q)
        dt = F.softplus(dt + self.dt_bias)
        # Use the upstream heavy-tailed positive activation for the magnitude of A.
        rate = a.clamp_min(0) + (1 - a.clamp_max(0)).reciprocal()
        transition_dt = dt if elapsed is None else dt * elapsed.unsqueeze(-1)
        log_decay = -rate.clamp_min(self.A_floor) * transition_dt
        trap = trap.sigmoid()
        increment = (math.pi * angle.tanh().unsqueeze(-2)) * transition_dt.unsqueeze(-1)
        if elapsed is not None:
            # Evolve through the whole gap but inject at most one observation's worth of input.
            dt = dt * elapsed.clamp(max=1).unsqueeze(-1)
        return (z.reshape(head_shape), v.reshape(head_shape), k, q, log_decay,
                dt * trap, dt * (1 - trap), increment)

    @staticmethod
    def _rank_layout(value):
        return value.squeeze(-2)

    @staticmethod
    def _elapsed(u, elapsed):
        if elapsed is not None and (elapsed.shape != u.shape[:-1] or elapsed.dtype != torch.float32
                                    or elapsed.device != u.device):
            raise ValueError("elapsed must be FP32 minutes for each input token on the input device")
        return elapsed

    @staticmethod
    def _rotate(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        width = 2 * cos.size(-1)
        pairs = tensor[..., :width].unflatten(-1, (-1, 2))
        even, odd = pairs.unbind(dim=-1)
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
        return torch.cat((rotated, tensor[..., width:]), dim=-1)

    @staticmethod
    def _phase(angle: torch.Tensor) -> torch.Tensor:
        return angle.remainder(2 * math.pi)

    def _output(self, y, z, v):
        y = y + self.D[:, None] * v
        if self.norm is not None:
            y = F.rms_norm(y, (self.headdim,), eps=self.norm.eps)
            y = y * self.norm.weight.view(self.nheads, self.headdim)
        return self._linear("out_proj", (y * F.silu(z)).flatten(-2))

    def prepare_dp4a_projections(self, *names: str, variant: str = "fused4"):
        """Prepare frozen, opt-in INT8 projections after placing the eval model on P40."""
        from .dp4a import DP4AProjection

        if self.training or any(name not in ("in_proj", "out_proj") for name in names):
            raise ValueError("select in_proj or out_proj on an eval-mode model")
        self._dp4a_projections = {name: DP4AProjection(getattr(self, name), variant) for name in names}

    def _linear(self, name, x):
        projection = self._dp4a_projections.get(name)
        if projection is None:
            return getattr(self, name)(x)
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("DP4A projections require eval mode and disabled autograd")
        return projection(x)

    def _pascal_device(self, device):
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (6, 1):
            raise RuntimeError("this backend requires a CUDA SM61 device")

    def _triton_step(self, u, state, elapsed=None):
        self._pascal_device(u.device)
        projected = self._linear("in_proj", u).contiguous()
        state = SISOState(*(t.contiguous() for t in state))
        next_state = SISOState(*(torch.empty_like(t) for t in state))
        output = torch.empty((u.size(0), self.d_inner), device=u.device, dtype=u.dtype)
        norm_weight = self.norm.weight if self.norm is not None else self.D
        arguments = (projected, self.dt_bias, self.B_bias, self.C_bias, self.B_norm.weight, self.C_norm.weight,
                     self.D, norm_weight, *state, output, *next_state,
                     self.D if elapsed is None else elapsed.contiguous())
        geometry = (self.nheads, self.ngroups, self.d_state, self.headdim, self.num_rope_angles, projected.size(1),
                    1 << (self.d_state-1).bit_length(), 1 << (self.headdim-1).bit_length(),
                    self.B_norm.eps, self.A_floor, self.norm is not None, self.dp4a_state_products, elapsed is not None)
        grid = u.size(0) * self.nheads
        with torch.cuda.device(u.device):
            launcher = getattr(self, '_compiled_recurrent_launcher', None)
            if launcher is None:
                from .pascal import recurrent_step

                recurrent_step[(grid,)](*arguments, *geometry, num_warps=self.kernel_warps, enable_fp_fusion=False)
            else:
                launcher(grid, arguments, geometry, self.kernel_warps)
        return self._linear("out_proj", output), next_state

    def step(self, u: torch.Tensor, state: SISOState | None = None, *, elapsed=None) -> tuple[torch.Tensor, SISOState]:
        """Advance every batch row by one token. The input state is read-only."""
        state = self._validate(u, state, 2)
        elapsed = self._elapsed(u, elapsed)
        if self.dp4a_state_products and (torch.is_grad_enabled() or self.step_backend != "triton"):
            raise RuntimeError("DP4A state products require the Triton step and disabled autograd")
        if elapsed is not None and self.dp4a_state_products:
            raise ValueError("elapsed-time steps require FP32 state products")
        if self.step_backend == "triton" and not torch.is_grad_enabled():
            return self._triton_step(u, state, elapsed)
        z, v, k, q, log_decay, now, lag, increment = self._project(u, elapsed)
        angle = self._phase(state.angle + increment)
        cos, sin = angle.cos(), angle.sin()
        k, q = self._rotate(k, cos, sin), self._rotate(q, cos, sin)
        previous = state.ssm + (lag[..., None] * state.value)[..., None] * state.key[..., None, :]
        matrix = log_decay.exp()[..., None, None] * previous
        matrix = matrix + (now[..., None] * v)[..., None] * k[..., None, :]
        y = (matrix @ q.unsqueeze(-1)).squeeze(-1)
        return self._output(y, z, v), SISOState(angle, matrix, k, v.clone())

    def _decay(self, a, scan=False):
        if scan:
            from .pascal import DecayMatrix

            self._pascal_device(a.device)
            return DecayMatrix.apply(a)
        length = a.size(-1)
        lower = self._lower[:length, :length]
        intervals = a.unsqueeze(-1).masked_fill(~lower, 0).cumsum(dim=-2)
        return intervals.masked_fill(lower.T, -torch.inf).exp()

    def _local_ssd(self, qh, kh, vh, a, *, observed_terms=None):
        if self.chunk_backend in ("torch", "scan"):
            transition = self._decay(a, scan=self.chunk_backend == "scan")
            if observed_terms is None:
                scores = qh @ kh.transpose(-2, -1)
            else:
                # A timestamp or token in the future must never contribute to the
                # current output, even through roundoff in a diagonal cancellation.
                key, now, lag_next = observed_terms
                length = a.size(-1)
                strict = self._lower[:length, :length]
                coefficient = torch.where(strict, (now + lag_next).unsqueeze(-2), now.unsqueeze(-2))
                scores = (qh @ key.transpose(-2, -1)) * coefficient
            y = (scores * transition) @ vh
            tail_decay = transition[..., -1, :]
        else:
            from .pascal import TiledChunk, tiled_chunk_values

            self._pascal_device(qh.device)
            quant = {"tiled": 0, "dp4a-qk": 1, "dp4a-qkv": 2}[self.chunk_backend]
            if torch.is_grad_enabled() and quant:
                raise RuntimeError("DP4A SSD requires disabled autograd")
            if torch.is_grad_enabled():
                y = TiledChunk.apply(qh, kh, vh, a, self.query_tile, self.kernel_warps)
            else:
                y = tiled_chunk_values(qh, kh, vh, a, self.query_tile, quant, self.kernel_warps, self.chunk_packing)
            # The final state's decay vector needs only one reverse scan.
            tail_decay = F.pad(a[..., 1:].flip(-1).cumsum(-1).flip(-1), (0, 1)).exp()
        return y, tail_decay

    def _state_product(self, lhs, rhs):
        if not self.dp4a_state_products:
            return lhs @ rhs
        from .pascal import dp4a_product

        if torch.is_grad_enabled():
            raise RuntimeError("DP4A state products require disabled autograd")
        self._pascal_device(lhs.device)
        return dp4a_product(lhs, rhs)

    def _ssd_block(self, projected, state, *, timed=False):
        _, v, k, q, log_decay, now, lag, increment = projected
        angle = self._phase(state.angle[:, None] + increment.cumsum(dim=1))
        cos, sin = angle.cos(), angle.sin()
        k, q = self._rotate(k, cos, sin), self._rotate(q, cos, sin)

        # Each previous-token term has the same propagation as its own-token term
        # after the first transition. The diagonal removes its contribution at t.
        lag_next = F.pad(lag[:, 1:], (0, 0, 0, 1))
        initial = state.ssm + (lag[:, 0, :, None] * state.value)[..., None] * state.key[..., None, :]
        qh, vh = q.transpose(1, 2), v.transpose(1, 2)
        kh = (k * (now + lag_next).unsqueeze(-1)).transpose(1, 2)
        a = log_decay.transpose(1, 2)
        plain = self.chunk_backend in ("torch", "scan")
        terms = (k.transpose(1, 2), now.transpose(1, 2), lag_next.transpose(1, 2)) if timed and plain else None
        y, tail_decay = self._local_ssd(qh, kh, vh, a, observed_terms=terms)
        y = y + self._state_product(qh, initial.transpose(-2, -1)) * a.cumsum(dim=-1).exp().unsqueeze(-1)
        final = initial * a.sum(dim=-1).exp()[..., None, None]
        final = final + self._state_product((vh * tail_decay[..., None]).transpose(-2, -1), kh)
        y = y.transpose(1, 2)
        if terms is None:
            diagonal = (q * k).sum(dim=-1) * (-lag_next if plain else now)
            y = y + v * diagonal.unsqueeze(-1)
        return y, SISOState(angle[:, -1].clone(), final, k[:, -1].clone(), v[:, -1].clone())

    def _batched_blocks(self, projected, state, blocks, *, timed=False):
        _, v, k, q, log_decay, now, lag, increment = (
            tensor[:, :blocks * self.chunk_size].unflatten(1, (blocks, self.chunk_size)) for tensor in projected
        )
        cumulative = increment.cumsum(dim=2)
        offsets = cumulative[:, :-1, -1].cumsum(dim=1)
        offsets = torch.cat((torch.zeros_like(offsets[:, :1]), offsets), dim=1)
        angle = self._phase(state.angle[:, None, None] + offsets[:, :, None] + cumulative)
        cos, sin = angle.cos(), angle.sin()
        k, q = self._rotate(k, cos, sin), self._rotate(q, cos, sin)
        lag_next = F.pad(lag[:, :, 1:], (0, 0, 0, 1))
        kh = (k * (now + lag_next).unsqueeze(-1)).transpose(2, 3)
        qh, vh, a = (x.transpose(2, 3) for x in (q, v, log_decay))
        # Batch independent work within chunks. Pass only the boundary state serially.
        plain = self.chunk_backend in ("torch", "scan")
        terms = None
        if timed and plain:
            terms = tuple(t.transpose(2, 3).flatten(0, 1) for t in (k, now, lag_next))
        local, tail = self._local_ssd(*(x.flatten(0, 1) for x in (qh, kh, vh, a)), observed_terms=terms)
        local, tail = (x.unflatten(0, (v.size(0), blocks)) for x in (local, tail))
        increments = self._state_product((vh * tail[..., None]).transpose(-2, -1), kh)
        decay = a.sum(-1).exp()[..., None, None]
        matrix, previous_k, previous_v = state.ssm, state.key, state.value
        starts = []
        for i in range(blocks):
            initial = matrix + (lag[:, i, 0, :, None] * previous_v)[..., None] * previous_k[..., None, :]
            starts.append(initial)
            matrix = initial * decay[:, i] + increments[:, i]
            previous_k, previous_v = k[:, i, -1], v[:, i, -1]
        off_diagonal = self._state_product(qh, torch.stack(starts, dim=1).transpose(-2, -1))
        y = local + off_diagonal * a.cumsum(-1).exp().unsqueeze(-1)
        y = y.transpose(2, 3)
        if terms is None:
            diagonal = (q * k).sum(dim=-1) * (-lag_next if plain else now)
            y = y + v * diagonal.unsqueeze(-1)
        return y.flatten(1, 2), SISOState(angle[:, -1, -1].clone(), matrix, previous_k.clone(), previous_v.clone())

    def chunk(self, u: torch.Tensor, state: SISOState | None = None, *, elapsed=None) -> tuple[torch.Tensor, SISOState]:
        """Advance a fixed-length batch, returning every output and its final state."""
        state = self._validate(u, state, 3)
        projected = self._project(u, self._elapsed(u, elapsed))
        outputs = []
        start = 0
        blocks = u.size(1) // self.chunk_size
        if self.chunk_order == "batched" and blocks > 1:
            y, state = self._batched_blocks(projected, state, blocks, timed=elapsed is not None)
            outputs.append(y)
            start = blocks * self.chunk_size
        for start in range(start, u.size(1), self.chunk_size):
            end = start + self.chunk_size
            y, state = self._ssd_block(tuple(tensor[:, start:end] for tensor in projected), state,
                                       timed=elapsed is not None)
            outputs.append(y)
        z, v = projected[:2]
        return self._output(torch.cat(outputs, dim=1), z, v), state

    def forward(self, u: torch.Tensor, state: SISOState | None = None, *, return_state: bool = False, elapsed=None):
        output, next_state = self.chunk(u, state, elapsed=elapsed)
        return (output, next_state) if return_state else output
