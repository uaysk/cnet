"""Mamba-3 MIMO recurrence and a blocked FP32 SSD implementation."""

# SPDX-License-Identifier: Apache-2.0
# CNET adapts the upstream Mamba-3 algorithms for FP32 execution on Pascal.
# See NOTICE and UPSTREAM-LICENSE for the upstream attribution and terms.

import torch
from torch import nn
from torch.nn import functional as F

from .siso import Mamba3SISO, SISOState


class Mamba3MIMO(Mamba3SISO):
    """Share one SSM per head across 1, 2, or 4 input and readout channels."""

    def __init__(self, d_model, *, rank=4, mimo_backend="ssd", **kwargs):
        if type(rank) is not int or rank not in (1, 2, 4):
            raise ValueError("MIMO rank must be 1, 2 or 4")
        if mimo_backend not in ("ssd", "ssd-fused", "recurrent"):
            raise ValueError("MIMO chunk backend must be ssd, ssd-fused or recurrent")
        super().__init__(d_model, _mimo_rank=rank, **kwargs)
        if self.chunk_backend != "torch" or self.dp4a_state_products:
            raise ValueError("MIMO requires FP32 state products and its own chunk backend")
        self.mimo_backend = mimo_backend
        initial = self.D.new_ones(self.nheads, rank, self.headdim)
        self.mimo_x = nn.Parameter(initial / rank)
        self.mimo_z = nn.Parameter(initial)
        self.mimo_o = nn.Parameter(initial / rank)

    def _state_shapes(self, batch):
        angle, ssm, key, value = super()._state_shapes(batch)
        return angle, ssm, (*key[:-1], self.rank, key[-1]), (*value[:-1], self.rank, value[-1])

    @staticmethod
    def _rank_layout(value):
        return value

    def _output(self, y, z, v):
        y = y + self.D[:, None, None] * v
        if self.norm is not None:
            y = F.rms_norm(y, (self.headdim,), eps=self.norm.eps)
            y = y * self.norm.weight.view(self.nheads, 1, self.headdim)
        gate = F.silu(z.unsqueeze(-2) * self.mimo_z)
        return self._linear("out_proj", (y * gate * self.mimo_o).sum(dim=-2).flatten(-2))

    def _recur(self, projected, state):
        _, v, k, q, a, now, lag, da = projected
        angle = self._phase(state.angle + da)
        cos, sin = angle.cos().unsqueeze(-2), angle.sin().unsqueeze(-2)
        k, q = self._rotate(k, cos, sin), self._rotate(q, cos, sin)
        previous = state.ssm + (state.value * lag[..., None, None]).transpose(-2, -1) @ state.key
        matrix = a.exp()[..., None, None] * previous + (v * now[..., None, None]).transpose(-2, -1) @ k
        y = q @ matrix.transpose(-2, -1)
        return y, SISOState(angle, matrix, k, v)

    def _triton_step(self, u, state, elapsed=None):
        from .pascal import recurrent_mimo_step, triton

        self._pascal_device(u.device)
        projected = self._linear("in_proj", u).contiguous()
        state = SISOState(*(t.contiguous() for t in state))
        next_state = SISOState(*(torch.empty_like(t) for t in state))
        output = u.new_empty(u.size(0), self.d_inner)
        norm_weight = self.norm.weight if self.norm is not None else self.D
        with torch.cuda.device(u.device):
            recurrent_mimo_step[(u.size(0) * self.nheads,)](
                projected, self.dt_bias, self.B_bias, self.C_bias, self.B_norm.weight, self.C_norm.weight,
                self.D, norm_weight, self.mimo_x, self.mimo_z, self.mimo_o, *state, output, *next_state,
                self.D if elapsed is None else elapsed.contiguous(), self.nheads, self.ngroups,
                self.d_state, self.headdim, self.num_rope_angles, self.rank, projected.size(1),
                triton.next_power_of_2(self.d_state), triton.next_power_of_2(self.headdim),
                self.B_norm.eps, self.A_floor, self.norm is not None, elapsed is not None,
                num_warps=self.kernel_warps, enable_fp_fusion=False,
            )
        return self._linear("out_proj", output), next_state

    def step(self, u, state=None, *, elapsed=None):
        state = self._validate(u, state, 2)
        elapsed = self._elapsed(u, elapsed)
        if self.step_backend == "triton" and not torch.is_grad_enabled():
            return self._triton_step(u, state, elapsed)
        z, values, *rest = self._project(u, elapsed)
        v = values.unsqueeze(-2) * self.mimo_x
        projected = (z, v, *rest)
        y, state = self._recur(projected, state)
        return self._output(y, z, v), state

    def _ssd(self, projected, state, *, timed=False):
        # Leading dimensions are batch, a possibly singleton block axis, then time and head.
        _, v, k, q, a, now, lag, da = projected
        cumulative = da.cumsum(dim=2)
        offsets = F.pad(cumulative[:, :-1, -1].cumsum(dim=1), (0, 0, 0, 0, 1, 0))
        angle = self._phase(state.angle[:, None, None] + offsets[:, :, None] + cumulative)
        cos, sin = angle.cos().unsqueeze(-2), angle.sin().unsqueeze(-2)
        k, q = self._rotate(k, cos, sin), self._rotate(q, cos, sin)
        lag_next = F.pad(lag[:, :, 1:], (0, 0, 0, 1))
        qh, vh = (t.transpose(2, 3).flatten(-3, -2) for t in (q, v))
        a = a.transpose(2, 3)
        b, blocks, heads, length = a.shape
        fused = self.mimo_backend == "ssd-fused"
        scan = fused and length <= 64 and a.is_cuda and torch.cuda.get_device_capability(a.device) == (6, 1)
        transition = self._decay(a, scan=scan)
        tail = transition[..., -1, :, None, None]
        weighted_k = k * (now + lag_next)[..., None, None]
        weighted_k = weighted_k.transpose(2, 3).flatten(-3, -2)
        direct_diagonal = fused or timed
        if direct_diagonal:
            # Share the trapezoidal coefficient across rank pairs and write the
            # diagonal directly, eliminating two same-token FP32 matmuls.
            kh = k.transpose(2, 3).flatten(-3, -2)
            full = (now + lag_next).transpose(2, 3).unsqueeze(-2)
            strict = self._lower[:length, :length]
            weight = transition * torch.where(strict, full, now.transpose(2, 3).unsqueeze(-2))
        else:
            kh, weight = weighted_k, transition
        scores = (qh @ kh.transpose(-2, -1)).unflatten(-2, (length, self.rank)).unflatten(-1, (length, self.rank))
        local = (scores * weight[..., :, None, :, None]).flatten(-4, -3).flatten(-2) @ vh
        carried_v = (v.transpose(2, 3) * tail).flatten(-3, -2)
        updates = carried_v.transpose(-2, -1) @ weighted_k
        decay = a.sum(-1).exp()[..., None, None]
        matrix, previous_k, previous_v = state.ssm, state.key, state.value
        starts = []
        for i in range(blocks):
            initial = matrix + (previous_v * lag[:, i, 0, :, None, None]).transpose(-2, -1) @ previous_k
            starts.append(initial)
            matrix = initial * decay[:, i] + updates[:, i]
            previous_k, previous_v = k[:, i, -1], v[:, i, -1]
        carry = qh @ torch.stack(starts, dim=1).transpose(-2, -1)
        carry = carry.view(b, blocks, heads, length, self.rank, self.headdim)
        y = local.view_as(carry) + carry * a.cumsum(-1).exp()[..., None, None]
        y = y.transpose(2, 3)
        if not direct_diagonal:
            y = y + (q @ k.transpose(-2, -1)) @ (v * -lag_next[..., None, None])
        return y.flatten(1, 2), SISOState(angle[:, -1, -1].clone(), matrix, previous_k.clone(), previous_v.clone())

    def chunk(self, u, state=None, *, elapsed=None):
        state = self._validate(u, state, 3)
        elapsed = self._elapsed(u, elapsed)
        if self.mimo_backend == "recurrent":
            outputs = []
            for i in range(u.size(1)):
                y, state = self.step(u[:, i], state, elapsed=None if elapsed is None else elapsed[:, i])
                outputs.append(y)
            return torch.stack(outputs, dim=1), state

        z, values, *rest = self._project(u, elapsed)
        v = values.unsqueeze(-2) * self.mimo_x
        projected = (z, v, *rest)
        chunk, blocks = self.chunk_size, u.size(1) // self.chunk_size
        outputs = []
        start = 0
        if self.chunk_order == "batched" and blocks > 1:
            start = blocks * chunk
            y, state = self._ssd(tuple(t[:, :start].unflatten(1, (blocks, chunk)) for t in projected), state,
                                 timed=elapsed is not None)
            outputs.append(y)
        for i in range(start, u.size(1), chunk):
            y, state = self._ssd(tuple(t[:, i:i + chunk].unsqueeze(1) for t in projected), state,
                                 timed=elapsed is not None)
            outputs.append(y)
        return self._output(torch.cat(outputs, dim=1), z, v), state
