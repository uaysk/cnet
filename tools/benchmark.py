"""Measure CNET-size FP32 workloads and preserved P40 assets on a Tesla P40."""

import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import subprocess
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from examples.cnet import CNetForecast, loss_for, synthetic
from mamba3_p40 import Mamba3SISO
from mamba3_p40.graph import GraphedStep
from tools.verify import compare, runtime_info, split_steps


def milliseconds(start):
    return (perf_counter_ns() - start) / 1e6


def measure(fn, iterations, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    memory = {"allocated_before_bytes": torch.cuda.memory_allocated(),
              "reserved_before_bytes": torch.cuda.memory_reserved()}
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iterations):
        start = perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        times.append(milliseconds(start))
    return {"iterations": iterations, "p50_ms": statistics.median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * iterations) - 1], **memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}


def gpu_sample():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.free,temperature.gpu",
        "--format=csv,noheader,nounits",
    ], text=True)
    keys = ("gpu", "driver", "utilization_pct", "free_mib", "temperature_c")
    return [dict(zip(keys, (field.strip() for field in row.split(",")), strict=True))
            for row in raw.strip().splitlines()]


def train_benchmark(model, batch, length):
    inputs, targets = synthetic(batch, length, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model(inputs), targets)
        loss.backward()
        optimizer.step()

    first = loss_for(model(inputs), targets).detach().item()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    update()
    torch.cuda.synchronize()
    cold = {"elapsed_ms": milliseconds(start), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    result = measure(update, iterations=24, warmup=5)
    last = loss_for(model(inputs), targets).detach().item()
    if not math.isfinite(last) or last >= first:
        raise AssertionError(f"synthetic training did not reduce loss: {first} -> {last}")
    optimizer.zero_grad(set_to_none=True)
    return {"batch": batch, "tokens": length, "optimizer_updates": 30,
            "loss_before": first, "loss_after": last, "first_update": cold, "warm": result}


@torch.no_grad()
def inference_benchmark(mixer):
    result = []
    for batch, length in ((1, 32), (4, 96), (8, 128)):
        inputs = torch.randn((batch, length, mixer.d_model), device="cuda")
        token = inputs[:, 0].contiguous()
        initial = mixer.initial_state(batch)
        expected, _ = mixer.chunk(inputs, initial)
        py_scan = measure(lambda: split_steps(mixer, inputs, initial), iterations=12, warmup=3)
        chunk = measure(lambda: mixer.chunk(inputs, initial), iterations=35)
        state = initial

        def advance():
            nonlocal state
            _, state = mixer.step(token, state)

        eager_step = measure(advance, iterations=60)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
        graph = GraphedStep(mixer, batch)
        torch.cuda.synchronize()
        capture = {"elapsed_ms": milliseconds(start), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        compare(graph(token), expected[:, 0])
        graph_step = measure(lambda: graph(token), iterations=60)
        result.append({"batch": batch, "tokens": length, "recurrent_prefill": py_scan, "chunk_ssd_prefill": chunk,
                       "eager_stateful_step": eager_step, "graph_initialize": capture, "graph_stateful_step": graph_step,
                       "fp32_cache_bytes": sum(t.numel() * t.element_size() for t in initial)})
        del graph
    return result


@torch.no_grad()
def dp4a_benchmark(mixer):
    from p40_int8 import Linear

    results = []
    for label, layer in (("packed_input_projection", mixer.in_proj), ("output_projection", mixer.out_proj)):
        int8 = Linear.from_linear(layer)
        for rows in (1, 8, 16):
            x = torch.randn((rows, layer.in_features), device="cuda")
            expected, approx = layer(x), int8(x)
            if not torch.isfinite(approx).all().item():
                raise AssertionError("DP4A output contains nonfinite values")
            diff = approx - expected
            results.append({"operation": label, "shape": [rows, layer.in_features, layer.out_features],
                            "max_abs_error": diff.abs().max().item(),
                            "relative_rms_error": (diff.square().mean() / expected.square().mean()).sqrt().item(),
                            "fp32": measure(lambda: layer(x), iterations=50),
                            "dp4a": measure(lambda: int8(x), iterations=50)})
    return {"supported_token_rows": [1, 16], "measurements": results}


def legacy_smoke():
    from causal_conv1d import causal_conv1d_fn
    from p40_mamba1 import Mamba
    import triton
    import triton.language as tl

    @triton.jit
    def add_one(x, y, width: tl.constexpr):
        coords = tl.arange(0, width)
        tl.store(y + coords, tl.load(x + coords) + 1.0)

    v = torch.arange(128, dtype=torch.float32, device="cuda")
    check = torch.empty_like(v)
    add_one[(1,)](v, check, 128)
    compare(check, v + 1, atol=0, rtol=0)
    x = torch.randn((2, 8, 32), device="cuda", requires_grad=True)
    w = torch.randn((8, 3), device="cuda", requires_grad=True)
    conv = causal_conv1d_fn(x, w)
    expected = F.conv1d(x, w[:, None], groups=8, padding=2)[..., :x.size(-1)]
    error = compare(conv, expected)
    conv.square().mean().backward()
    if not all(torch.isfinite(t.grad).all().item() for t in (x, w)):
        raise AssertionError("causal-conv1d backward failed")
    model = Mamba(d_model=32, d_state=16, d_conv=3, device="cuda", dtype=torch.float32)
    tokens = torch.randn((2, 32, 32), device="cuda", requires_grad=True)
    outputs = model(tokens)
    outputs.square().mean().backward()
    if not torch.isfinite(outputs).all().item() or not torch.isfinite(tokens.grad).all().item():
        raise AssertionError("Mamba-1 FP32 forward/backward failed")
    return {"triton": triton.__version__, "triton_vector_add_bitwise": True,
            "causal_conv1d": importlib.metadata.version("causal-conv1d"), "causal_conv_max_abs": error,
            "mamba1": importlib.metadata.version("p40-mamba1"), "mamba1_forward_backward_finite": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    before = gpu_sample()
    start = perf_counter_ns()
    runtime = runtime_info("cuda", require_p40=True)
    context_ms = milliseconds(start)
    torch.manual_seed(125)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    model = CNetForecast().to("cuda")
    cache = model.mixer.initial_state(1)
    torch.cuda.synchronize()
    cold = {"context_elapsed_ms": context_ms, "model_and_cache_elapsed_ms": milliseconds(start),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "cache_bytes": sum(t.numel() * t.element_size() for t in cache)}
    del cache
    training = train_benchmark(model, batch=4, length=96)
    model.eval()
    torch.cuda.empty_cache()
    inference = inference_benchmark(model.mixer)
    dp4a = dp4a_benchmark(model.mixer)
    legacy = legacy_smoke()
    report = {"runtime": runtime, "before": before, "after": gpu_sample(), "initialization": cold,
              "training": training, "inference": inference, "dp4a_projection_probe": dp4a,
              "legacy_smoke": legacy}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
