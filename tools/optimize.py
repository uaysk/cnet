"""P40 correctness and attribution benchmarks for the optional SISO optimizations."""

import argparse
import copy
from functools import partial
import json
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns

import torch

from examples.cnet import CNetForecast, CNetStream, loss_for, synthetic
from examples.cnet_batch import BatchedCNetStream, ResidentSteps
from mamba3_p40 import Mamba3SISO, SISOState
from mamba3_p40.dp4a import DP4AProjection, quantize_rows
from mamba3_p40.graph import GraphedChunk, GraphedStep, capture_cuda
from mamba3_p40.pascal import tiled_chunk_values, torch_chunk_values
from tools.benchmark import gpu_sample
from tools.verify import compare_run, runtime_info


def measure_all(cases, repeats=24):
    for run in cases.values():
        for _ in range(4):
            run()
    torch.cuda.synchronize()
    samples = {name: [] for name in cases}
    for round_number in range(repeats):
        keys = tuple(cases) if round_number % 2 == 0 else tuple(reversed(cases))
        for name in keys:
            start = perf_counter_ns()
            cases[name]()
            torch.cuda.synchronize()
            samples[name].append((perf_counter_ns() - start) / 1000)
    return {name: {"p50_us": statistics.median(nums), "p95_us": sorted(nums)[(95 * len(nums) + 99) // 100 - 1],
                   "n": len(nums)} for name, nums in samples.items()}


def device_time(run, *, repeats=12, calls=32):
    def bundle():
        for _ in range(calls):
            out = run()
        return out

    graph, _ = capture_cuda(bundle, torch.device("cuda"))
    for _ in range(4):
        graph.replay()
    measurements = []
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(repeats):
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        measurements.append(begin.elapsed_time(end) * 1000 / calls)
    return statistics.median(measurements)


def accuracy(actual, expected):
    error = (actual - expected).float()
    if not torch.isfinite(error).all().item():
        raise AssertionError("non-finite difference in optimization test")
    return {"max_abs": error.abs().max().item(),
            "relative_rms": (error.square().mean() / expected.square().mean().clamp_min(1e-12)).sqrt().item()}


def fresh_mixer(source, **options):
    model = Mamba3SISO(source.d_model, d_state=source.d_state, headdim=source.headdim,
                      ngroups=source.ngroups, rope_fraction=2 * source.num_rope_angles / source.d_state,
                      is_outproj_norm=source.norm is not None, device="cuda", **options).eval()
    model.load_state_dict(source.state_dict())
    return model


@torch.no_grad()
def kernel_correctness(source):
    data = torch.randn(4, 95, source.d_model, device="cuda")
    initial = SISOState(*(torch.randn_like(x) * .2 for x in source.initial_state(4)))
    ref = source.chunk(data, initial)
    results = {}
    options = {
        "reordered_torch": dict(chunk_order="batched"),
        "tiled_fp32": dict(chunk_order="batched", chunk_backend="tiled"),
        "dp4a_qk": dict(chunk_order="batched", chunk_backend="dp4a-qk"),
        "dp4a_qkv": dict(chunk_order="batched", chunk_backend="dp4a-qkv"),
        "dp4a_full": dict(chunk_order="batched", chunk_backend="dp4a-qkv", dp4a_state_products=True),
    }
    for name, configuration in options.items():
        model = fresh_mixer(source, **configuration)
        if name == "dp4a_full":
            model.prepare_dp4a_projections("in_proj", "out_proj")
        for packing in (("tile", "chunk") if "dp4a" in name else ("tile",)):
            model.chunk_packing = packing
            got = model.chunk(data, initial)
            if name.startswith("dp4a"):
                changed = data.clone()
                changed[:, 15:] = data[:, 15:] * 40 + 9
                torch.testing.assert_close(model.chunk(changed, initial)[0][:, :15], got[0][:, :15],
                                           atol=2e-6, rtol=2e-5)
                if name != "dp4a_full":
                    for restored, expected in zip(got[1], ref[1], strict=True):
                        torch.testing.assert_close(restored, expected, atol=5e-6, rtol=4e-5)
                results[f"{name}_{packing}"] = {"output": accuracy(got[0], ref[0]),
                    "cache_max_abs": {key: (x - y).abs().max().item()
                                      for key, x, y in zip(SISOState._fields, got[1], ref[1], strict=True)},
                    "future_perturbation_preserves_prefix": True}
            else:
                results[name] = compare_run(got, ref, atol=3e-5, rtol=2e-4)
    # Exercise non-power-of-two state and head dimensions and length-one tails.
    quirky = Mamba3SISO(20, d_state=30, headdim=10, ngroups=2, chunk_size=8,
                       device="cuda", is_outproj_norm=True).eval()
    data = torch.randn(2, 17, 20, device="cuda")
    expected = quirky.chunk(data)
    quirky.chunk_backend, quirky.chunk_order = "tiled", "batched"
    results["non_power_of_two"] = compare_run(quirky.chunk(data), expected)
    anchor = expected[1]
    step_expected = quirky.step(data[:, -1], anchor)
    quirky.step_backend = "triton"
    results["non_power_of_two_step"] = compare_run(quirky.step(data[:, -1], anchor), step_expected)

    for use_int8 in (False, True):
        variant = fresh_mixer(source, step_backend="triton", dp4a_state_products=use_int8)
        x = torch.randn(2, 768, source.d_model, device="cuda")
        s, r = source.initial_state(2), source.initial_state(2)
        worst = {"output": 0.0, **dict.fromkeys(SISOState._fields, 0.0)}
        for token in x.unbind(1):
            got, s = variant.step(token, s)
            exp, r = source.step(token, r)
            errors = compare_run((got, s), (exp, r), atol=0.04 if use_int8 else 8e-5, rtol=0.03 if use_int8 else 3e-4)
            for name, error in errors.items():
                worst[name] = max(worst[name], error)
        results["replay_dp4a_readout" if use_int8 else "replay_triton"] = worst
    fully_quantized = fresh_mixer(source, step_backend="triton", dp4a_state_products=True)
    fully_quantized.prepare_dp4a_projections("in_proj", "out_proj")
    x = torch.randn(2, 512, source.d_model, device="cuda")
    s, r = source.initial_state(2), source.initial_state(2)
    approximate, reference = [], []
    for token in x.unbind(1):
        y, s = fully_quantized.step(token, s)
        expected, r = source.step(token, r)
        approximate.append(y)
        reference.append(expected)
    angle_error = (s.angle - r.angle + torch.pi).remainder(2 * torch.pi) - torch.pi
    results["replay_all_dp4a"] = {"tokens": x.size(1),
        "output": accuracy(torch.stack(approximate), torch.stack(reference)),
        "final_state_max_abs": dict(angle=angle_error.abs().max().item(),
            **{name: accuracy(getattr(s, name), getattr(r, name))["max_abs"]
               for name in ("ssm", "key", "value")})}
    return results


def verify_gradient(source):
    u = torch.randn(2, 55, source.d_model, device="cuda").requires_grad_()
    cache = SISOState(*(torch.randn_like(x).requires_grad_() for x in source.initial_state(2)))

    def run(model):
        output, new_cache = model.chunk(u, cache)
        loss = output.square().mean() + sum(t.sin().mean() for t in new_cache)
        return torch.autograd.grad(loss, (u, *cache, *model.parameters()))

    base = run(source)
    candidate = run(fresh_mixer(source, chunk_size=16, chunk_order="batched", chunk_backend="tiled"))
    for a, b in zip(candidate, base, strict=True):
        torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-4)
    return max((a - b).abs().max().item() for a, b in zip(candidate, base, strict=True))


@torch.no_grad()
def verify_stream(model):
    baseline = CNetStream(model, "same")
    optimized = copy.deepcopy(model)
    optimized.fuse_heads()
    optimized.mixer.step_backend = "triton"
    stream = BatchedCNetStream(optimized, "same", capacity=4, graph_batch=4, direct_slots=True)
    worst = 0.0
    ticks = ((60, (0, 1, 2, 3)), (119, (0, 1, 2, 3)), (170, (2, 0)), (900, (3,)),
             (960, (2, 4)))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "stream.pt"
        for ts, ids in ticks:
            if ts == 170:
                stream.save(path)
                stream.restore(path)
            if ts == 960:
                baseline.reset("2")
                stream.reset("2")
                baseline.reset("1")
                stream.reset("1")
            items = [(str(i), ts, [i / 5, float("nan"), .2], [True, False, ts != 170]) for i in ids]
            result = stream.update_many(items)
            for item in items:
                expected = baseline.update(*item)
                actual = result[item[0]]
                for name in expected:
                    torch.testing.assert_close(actual[name], expected[name], atol=4e-6, rtol=4e-5)
                    worst = max(worst, (actual[name] - expected[name]).abs().item())
        assert stream.runner.direct_graph is not None and stream.runner.captured is not None
        before = stream.entities["2"].timestamp
        try:
            stream.update_many([items[0], items[0]])
        except ValueError:
            assert stream.entities["2"].timestamp == before
        else:
            raise AssertionError("accepted duplicate or stale packet")
    return {"max_abs": worst, "snapshot": True, "ragged_fallback": True, "contiguous_graph": True,
            "gap_reset_and_slot_reuse": True}


@torch.no_grad()
def measure_step(source):
    results = {}
    for batch in (1, 4, 8):
        token = torch.randn(batch, source.d_model, device="cuda")
        state = source.initial_state(batch)
        variants = {
            "torch": fresh_mixer(source),
            "triton2": fresh_mixer(source, step_backend="triton", kernel_warps=2),
            "triton4": fresh_mixer(source, step_backend="triton", kernel_warps=4),
            "triton8": fresh_mixer(source, step_backend="triton", kernel_warps=8),
            "triton_dp4a_readout": fresh_mixer(source, step_backend="triton", dp4a_state_products=True),
        }
        for variant in ("staged", "fused4", "fused8"):
            model = fresh_mixer(source, step_backend="triton")
            model.prepare_dp4a_projections("in_proj", "out_proj", variant=variant)
            variants[f"triton_dp4a_projections_{variant}"] = model
        results[str(batch)] = {
            "eager": measure_all({name: partial(model.step, token, state) for name, model in variants.items()}),
            "graph": measure_all({name: partial(GraphedStep(model, batch), token) for name, model in variants.items()}),
        }
    return results


@torch.no_grad()
def local_tile_test():
    report = {}
    for batch_heads, length in ((4, 16), (16, 32), (48, 32), (32, 64)):
        heads = 4
        batch = batch_heads // heads
        q, k = (torch.randn(batch, heads, length, 32, device="cuda") for _ in range(2))
        v = torch.randn(batch, heads, length, 16, device="cuda")
        a = -torch.rand((batch, heads, length), device="cuda") * .1
        operands = q, k, v, a
        reference = torch_chunk_values(*operands)
        cases = {"torch": partial(torch_chunk_values, *operands)}
        for tile, warps in ((1, 2), (2, 2), (2, 4), (4, 4), (8, 4)):
            for quant, name in ((0, "fp32"), (1, "dp4a_qk"), (2, "dp4a_qkv")):
                for packing in (("tile", "chunk") if quant else ("tile",)):
                    label = f"{name}_{tile}x{warps}_{packing}"
                    cases[label] = partial(tiled_chunk_values, *operands, tile, quant, warps, packing)
        variants = {}
        for name, call in cases.items():
            output = call()
            variants[name] = {"gpu_us": device_time(call), "relative_rms": accuracy(output, reference)["relative_rms"]}
        report[f"{batch_heads}x{length}"] = variants
    return report


@torch.no_grad()
def measure_prefill(source, local):
    report = {}
    best = {}
    for prefix in ("fp32", "dp4a_qk", "dp4a_qkv"):
        variants = local["48x32"]
        label = min((name for name in variants if name.startswith(prefix + "_")), key=lambda x: variants[x]["gpu_us"])
        tile, packing = label.removeprefix(prefix + "_").split("_")
        rows, warps = map(int, tile.split("x"))
        best[prefix] = dict(query_tile=rows, kernel_warps=warps, chunk_packing=packing)
    for batch, length in ((1, 32), (4, 96), (8, 128)):
        x = torch.randn(batch, length, source.d_model, device="cuda")
        variants = {
            **{f"torch_{size}": fresh_mixer(source, chunk_size=size) for size in (16, 32, 64)},
            "torch_reordered": fresh_mixer(source, chunk_order="batched"),
            "fa2_like_sequential": fresh_mixer(source, chunk_backend="tiled", **best["fp32"]),
            "fa2_like_reordered": fresh_mixer(source, chunk_backend="tiled", chunk_order="batched", **best["fp32"]),
            "dp4a_qk_reordered": fresh_mixer(source, chunk_backend="dp4a-qk", chunk_order="batched", **best["dp4a_qk"]),
            "dp4a_qkv_reordered": fresh_mixer(source, chunk_backend="dp4a-qkv", chunk_order="batched", **best["dp4a_qkv"]),
            "dp4a_all_products": fresh_mixer(source, chunk_backend="dp4a-qkv", chunk_order="batched",
                                             dp4a_state_products=True, **best["dp4a_qkv"]),
        }
        variants["dp4a_all_products"].prepare_dp4a_projections("in_proj", "out_proj")
        report[f"{batch}x{length}"] = measure_all({name: partial(model.chunk, x) for name, model in variants.items()})
    return report, best


def train_measure(source):
    inputs, targets = synthetic(4, 96, "cuda")
    variants = {}
    for name in ("reference", "reordered", "tiled", "head_fused", "tiled_and_reordered"):
        model = copy.deepcopy(source).train()
        model.mixer.chunk_order = "batched" if name in ("reordered", "tiled_and_reordered") else "sequential"
        model.mixer.chunk_backend = "tiled" if name.startswith("tiled") else "torch"
        if name == "head_fused":
            model.fuse_heads()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)

        def update(model=model, optimizer=optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss_for(model(inputs), targets).backward()
            optimizer.step()

        variants[name] = update
    return measure_all(variants, repeats=16)


def stream_cases(source, batch):
    cases = {}
    configurations = dict(
        reference=(False, False, False, False, False, False, False),
        heads=(True, False, False, False, False, False, False),
        microbatch=(False, True, False, False, False, False, False),
        resident=(False, True, True, False, False, False, False),
        resident_direct=(False, True, True, False, True, False, False),
        whole_graph=(False, True, True, True, False, False, False),
        whole_graph_direct=(False, True, True, True, True, False, False),
        whole_graph_triton=(False, True, True, True, True, True, False),
        all_fp32=(True, True, True, True, True, True, False),
        all_dp4a=(True, True, True, True, True, True, True),
    )
    for name, (heads, micro, resident, graph, direct, triton, int8) in configurations.items():
        net = copy.deepcopy(source)
        if heads:
            net.fuse_heads()
        if triton:
            net.mixer.step_backend = "triton"
        if int8:
            net.mixer.dp4a_state_products = True
            net.mixer.prepare_dp4a_projections("in_proj", "out_proj")
            net.prepare_dp4a_projections("input_proj", "heads")
        runner = (BatchedCNetStream(net, name, capacity=batch * 2 if resident else None,
                                    graph_batch=batch if graph else None, direct_slots=direct)
                  if micro else CNetStream(net, name))

        def ticks(runner=runner, micro=micro):
            time = 0
            while True:
                time += 60
                items = [(str(i), time, [i / 10, .2, .1], [True, True, i % 2 == 0]) for i in range(batch)]
                yield runner.update_many(items) if micro else [runner.update(*item) for item in items]

        cases[name] = ticks().__next__
    return cases


@torch.no_grad()
def cnet_controls(model):
    fused = copy.deepcopy(model)
    fused.fuse_heads()
    fused.mixer.step_backend = "triton"
    reports = {}
    for batch in (1, 4, 8):
        vectors = torch.randn((batch, model.heads["traffic"].in_features), device="cuda")
        before, after = model.predictions(vectors), fused.predictions(vectors)
        for name in before:
            torch.testing.assert_close(before[name], after[name], atol=5e-7, rtol=1e-5)
        rows = torch.zeros(batch, model.input_proj.in_features, device="cuda")
        direct = ResidentSteps(fused, batch * 2, batch, True)
        gather = ResidentSteps(fused, batch * 2, batch, False)
        cases = {name: partial(session, rows, list(range(batch)), [False] * batch)
                 for name, session in (("resident_graph_gather", gather), ("resident_graph_direct", direct))}
        reports[str(batch)] = {"heads_device_us": {"separate": device_time(partial(model.predictions, vectors)),
                                                  "fused": device_time(partial(fused.predictions, vectors))},
                               "resident_already_encoded": measure_all(cases)}
    return reports


@torch.no_grad()
def prefill_graphs(source, best):
    results = {}
    for batch, length in ((4, 96), (8, 128)):
        input = torch.randn(batch, length, source.d_model, device="cuda")
        initial = SISOState(*(torch.rand_like(x) * .2 for x in source.initial_state(batch)))
        variants = {
            "torch32": fresh_mixer(source),
            "reordered_torch": fresh_mixer(source, chunk_order="batched"),
            "reordered_tiled_fp32": fresh_mixer(source, chunk_order="batched", chunk_backend="tiled", **best["fp32"]),
            "reordered_dp4a_qk": fresh_mixer(source, chunk_order="batched", chunk_backend="dp4a-qk", **best["dp4a_qk"]),
        }
        cases = {}
        for name, model in variants.items():
            graph = GraphedChunk(model, batch, length)
            compare_run(graph(input, initial), model.chunk(input, initial), atol=0, rtol=0)
            compare_run(graph(input), model.chunk(input), atol=0, rtol=0)
            cases[name] = partial(graph, input, initial)
        results[f"{batch}x{length}"] = measure_all(cases)
    return results


@torch.no_grad()
def projection_measure(source):
    report = {}
    for name, layer in (("input", source.in_proj), ("output", source.out_proj)):
        prepared = {kind: DP4AProjection(layer, kind) for kind in ("staged", "fused4", "fused8")}
        staged_gemm = DP4AProjection(layer, activation_backend="torch")
        report[name] = {}
        for rows in (1, 4, 16, 96, 384):
            tokens = torch.randn(rows, layer.in_features, device="cuda")
            variants = {"fp32": layer, **(prepared if rows <= 16 else {
                "dp4a_gemm_torch": staged_gemm, "dp4a_gemm_triton": prepared["fused4"],
            })}
            calls = {kind: partial(fn, tokens) for kind, fn in variants.items()}
            report[name][str(rows)] = {kind: {"gpu_us": device_time(run),
                     "relative_rms": accuracy(run(), layer(tokens))["relative_rms"]} for kind, run in calls.items()}
            quantized, _ = quantize_rows(tokens)
            report[name][str(rows)]["bare_dp4a_gemm_gpu_us"] = device_time(
                partial(staged_gemm.mm, quantized, staged_gemm.packed),
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    info = runtime_info("cuda", True)
    torch.manual_seed(913)
    model = CNetForecast().cuda()
    inputs, targets = synthetic(4, 96, "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        loss_for(model(inputs), targets).backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    report = {"runtime": info, "device_before": gpu_sample()}

    def save(name, result):
        report[name] = result
        updated = args.out.with_suffix(".tmp")
        updated.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        updated.replace(args.out)
        print(name, flush=True)

    save("kernel_accuracy", kernel_correctness(model.mixer))
    save("training_gradient_max_abs", verify_gradient(model.mixer))
    save("cnet_accuracy", verify_stream(model))
    save("step", measure_step(model.mixer))
    save("local_tile_tuning", local_tile_test())
    prefill, best = measure_prefill(model.mixer, report["local_tile_tuning"])
    save("prefill", prefill)
    save("selected_tiles", best)
    save("prefill_graphs", prefill_graphs(model.mixer, best))
    save("projections", projection_measure(model.mixer))
    save("training", train_measure(model))
    save("cnet", {str(batch): measure_all(stream_cases(model, batch)) for batch in (1, 4, 8)})
    save("cnet_controls", cnet_controls(model))
    save("device_after", gpu_sample())


if __name__ == "__main__":
    main()
