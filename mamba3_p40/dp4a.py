"""Prepared DP4A linear projections using the preserved P40 runtime."""

from functools import partial

import torch


def quantize_rows(value):
    maximum = value.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 127, 1.0)
    packed = (value / scale).round().clamp(-127, 127).to(torch.int8).contiguous()
    return packed, scale


class DP4AProjection:
    """Frozen weight packing with fused or staged decode and DP4A GEMM for prefill."""

    @torch.no_grad()
    def __init__(self, linear, variant="fused4", *, activation_backend="triton"):
        from p40_int8 import Linear, mm
        from p40_runtime.quantization import FusedInt8Linear, _source_id

        if (not linear.weight.is_cuda or torch.cuda.get_device_capability(linear.weight.device) != (6, 1)
                or linear.weight.dtype != torch.float32 or linear.training):
            raise ValueError("expected an FP32 eval-mode linear on CUDA SM61")
        if variant == "staged":
            self.small = Linear.from_linear(linear, detect_mutation=False)
        elif variant in ("fused4", "fused8"):
            fused = FusedInt8Linear.from_linear(linear, detect_mutation=False)
            self.small = partial(fused, warps=int(variant[-1]))
        else:
            raise ValueError("unknown DP4A projection variant")
        if activation_backend not in ("torch", "triton"):
            raise ValueError("expected torch or triton activation quantization")
        self.activation_backend = activation_backend
        self.linear = linear
        self.signature = _source_id(linear)
        self.source_id = _source_id
        self.mm = mm
        self.packed, scale = quantize_rows(linear.weight)
        self.scale = scale.T.contiguous()

    def __call__(self, x):
        if self.linear.training or torch.is_grad_enabled() or self.signature != self.source_id(self.linear):
            raise RuntimeError("prepare DP4A again after changing weights or device; use it with no_grad in eval mode")
        flat = x.reshape(-1, x.size(-1)).contiguous()
        if flat.size(0) <= 16:
            result = self.small(flat)
        elif self.activation_backend == "triton":
            from .pascal import quantized_linear

            result = quantized_linear(self.mm, flat, self.packed, self.scale, self.linear.bias)
        else:
            activation, scale = quantize_rows(flat)
            result = self.mm(activation, self.packed).float() * scale * self.scale
            if self.linear.bias is not None:
                result = result + self.linear.bias
        return result.view(*x.shape[:-1], self.linear.out_features)
