"""Compare the port against the pinned upstream FP32 reference and exercise state recovery."""

import argparse
import ast
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile

from einops import rearrange, repeat
import torch
from torch import nn
from torch.nn import functional as F

from examples.cnet import CNetForecast, CNetStream
from mamba3_p40 import Mamba3SISO, SISOState
from mamba3_p40.graph import GraphedStep


REVISION = "e9594ce1c732d97440f0332fdc43170a2294dbfa"
FILES = {
    "mamba_ssm/modules/mamba3.py": "930c3dfa04dea8444b1c9ee8b6ac9cbbc7ef492dc5ae1f4c83051ef953eca33c",
    "tests/ops/triton/test_mamba3_siso.py": "b68ec350f557a4124516f7d1c916ec756a48389fed4387791aadb74492531e85",
    "tests/ops/tilelang/test_mamba3_mimo.py": "2259f1f32b4c58ef3ed2976076bd4ab6a50382a9902a16fbfbac404a1fde3618",
}


class ReferenceNorm(nn.Module):
    def __init__(self, size, eps, device=None, dtype=None, group_size=None, norm_before_gate=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.group_size = group_size or size
        self.eps = eps
        assert norm_before_gate

    def forward(self, x, z=None):
        grouped = x.unflatten(-1, (-1, self.group_size))
        y = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + self.eps)
        y = y.flatten(-2) * self.weight
        return y if z is None else y * z * z.sigmoid()


def load_definitions(root, relative_path, names, scope):
    path = root / relative_path
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != FILES[relative_path]:
        raise ValueError(f"{path} differs from pinned revision {REVISION}")
    template = ast.parse(contents, filename=str(path))
    definitions = [node for node in template.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert len(definitions) == len(names)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)


class UpstreamReference:
    def __init__(self, source):
        from typing import Optional, Tuple

        self.scope = dict(torch=torch, nn=nn, F=F, math=math, rearrange=rearrange, repeat=repeat,
                          Optional=Optional, Tuple=Tuple, RMSNormGated=ReferenceNorm,
                          mamba3_siso_combined=self.kernel)
        load_definitions(source, "tests/ops/triton/test_mamba3_siso.py",
                         ("_segsum", "mamba3_siso_step_ref", "mamba3_siso_fwd_ref"), self.scope)
        load_definitions(source, "mamba_ssm/modules/mamba3.py", ("heavy_tail_activation", "Mamba3"), self.scope)
        self.module = self.scope["Mamba3"]

    def kernel(self, **kwargs):
        assert kwargs.pop("Input_States") is None and not kwargs.pop("return_final_states")
        assert kwargs.pop("cu_seqlens") is None
        chunk_size = kwargs.pop("chunk_size")
        if self.mode == "recurrence":
            output, state = self.scope["mamba3_siso_step_ref"](**kwargs, Input_States=self.initial_state)
        else:
            output, state = self.scope["mamba3_siso_fwd_ref"](
                **kwargs, Initial_States=self.initial_state, chunk_size=chunk_size,
            )
        self.final_state = SISOState(*state)
        return output

    def run(self, model, u, initial_state, mode="recurrence"):
        self.initial_state = initial_state
        self.mode = mode
        output = model(u)
        return output, self.final_state


def compare(actual, expected, *, circular=False, atol=2.5e-5, rtol=2.0e-4):
    if circular:
        actual = (actual - expected + math.pi).remainder(2 * math.pi) - math.pi
        expected = torch.zeros_like(actual)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return (actual - expected).abs().max().item()


def compare_run(actual, expected, **tolerances):
    out, state = actual
    ref, ref_state = expected
    return {"output": compare(out, ref, **tolerances), **{
        name: compare(a, b, circular=name == "angle", **tolerances)
        for name, a, b in zip(SISOState._fields, state, ref_state, strict=True)
    }}


def split_steps(model, u, state):
    outputs = []
    for token in u.unbind(dim=1):
        val, state = model.step(token, state)
        outputs.append(val)
    return torch.stack(outputs, dim=1), state


def compare_gradients(actual, expected, inputs, left_params, right_params, *, retain_actual=False):
    def objective(run):
        output, cache = run
        return output.square().mean() + sum(t.sin().mean() for t in cache)

    names = ["input", *SISOState._fields, *left_params]
    left = torch.autograd.grad(objective(actual), (*inputs, *left_params.values()), retain_graph=retain_actual)
    right = torch.autograd.grad(objective(expected), (*inputs, *right_params.values()), retain_graph=True)
    return {name: compare(a, b) for name, a, b in zip(names, left, right, strict=True)}


def verify_case(reference, device, batch, length, **shape):
    model = Mamba3SISO(32, device=device, **shape)
    official = reference.module(32, device=device, dtype=torch.float32, **shape)
    official.load_state_dict(model.state_dict(), strict=True)
    u = (torch.randn(batch, length, 32, device=device) * 1.3).requires_grad_()
    initial = SISOState(*(torch.rand_like(t).mul(0.2).requires_grad_() for t in model.initial_state(batch)))
    before = SISOState(*(t.detach().clone() for t in initial))
    expected = reference.run(official, u, initial)
    actual = model(u, initial, return_state=True)
    split = max(1, length // 3)
    partial, prefix = model.chunk(u[:, :split], initial)
    if split < length:
        rest, final = split_steps(model, u[:, split:], prefix)
        resumed = torch.cat((partial, rest), dim=1), final
        tail, new_state = model.chunk(u[:, split:], prefix)
        continued = torch.cat((partial, tail), dim=1), new_state
    else:
        resumed = partial, prefix
        continued = model.chunk(u, initial)
    direct_steps = split_steps(model, u, initial)
    torch.testing.assert_close(model(u), reference.run(official, u, None)[0], atol=2.5e-5, rtol=2.0e-4)
    for current, original in zip(initial, before, strict=True):
        torch.testing.assert_close(current, original, atol=0, rtol=0)
    metrics = {
        "batch": batch, "length": length, **shape,
        "full_vs_upstream": compare_run(actual, expected),
        "step_vs_upstream": compare_run(direct_steps, expected),
        "continued_chunks_vs_upstream": compare_run(continued, expected),
        "prefix_step_vs_upstream": compare_run(resumed, expected),
        "upstream_quadratic_vs_recurrence": compare_run(reference.run(official, u, initial, "quadratic"), expected),
    }
    if split < length:
        y, detached = model.chunk(u[:, split:], prefix.detach())
        input_grad, = torch.autograd.grad(y.square().mean() + detached.ssm.square().mean(), u)
        if torch.count_nonzero(input_grad[:, :split]).item() != 0:
            raise AssertionError("detached cache still backpropagated into the prefix")
        prefix_grad, = torch.autograd.grad(resumed[0][:, split:].square().mean(), u, retain_graph=True)
        if torch.count_nonzero(prefix_grad[:, :split]).item() == 0:
            raise AssertionError("chunk unexpectedly cut cross-boundary gradients")
    left_params, right_params = (dict(m.named_parameters()) for m in (model, official))
    assert list(left_params) == list(right_params)
    for label, run in (("full", actual), ("step", direct_steps), ("prefix_step", resumed), ("chunks", continued)):
        metrics[f"{label}_gradient_max_abs"] = compare_gradients(
            run, expected, (u, *initial), left_params, right_params, retain_actual=label == "prefix_step",
        )
    return metrics


@torch.no_grad()
def verify_long_run(reference, device):
    model = Mamba3SISO(32, device=device, is_outproj_norm=True, chunk_size=32).eval()
    official = reference.module(32, d_state=32, headdim=16, device=device, dtype=torch.float32,
                                is_outproj_norm=True, chunk_size=32).eval()
    official.load_state_dict(model.state_dict(), strict=True)
    length = 1536
    u = torch.randn(1, length, 32, device=device) * 1.8
    original = SISOState(*(torch.randn_like(t) * 0.15 for t in model.initial_state(1)))
    expected = reference.run(official, u, original)
    ranges = ((0, 31), (31, 197), (197, 221), (221, 640), (640, 1400), (1400, length))
    state = original
    outputs = []
    for start, end in ranges:
        if start in (197, 640):
            buffer = io.BytesIO()
            torch.save(tuple(t.cpu() for t in state), buffer)
            buffer.seek(0)
            state = SISOState(*(t.to(device) for t in torch.load(buffer, weights_only=True)))
        run = split_steps if start in (197, 1400) else Mamba3SISO.chunk
        output, state = run(model, u[:, start:end], state)
        outputs.append(output)
    return {"tokens": length, "restart_offsets": [197, 640], "step_tokens": 160,
            "max_abs": compare_run((torch.cat(outputs, dim=1), state), expected, atol=7.5e-4, rtol=5e-4)}


def verify_stream(device):
    model = CNetForecast().to(device).eval()
    main, isolated = (CNetStream(model, "same-checkpoint") for _ in range(2))
    first = ("node-a", 60, [1, 2, 3], [True, True, True])
    main.update(*first)
    main.update("node-b", 60, [0, -1, 1], [True, True, True])
    isolated.update(*first)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "session.pt"
        main.save(path)
        restarted = CNetStream(model, "same-checkpoint")
        restarted.restore(path)
        invalid = CNetStream(model, "different-checkpoint")
        try:
            invalid.restore(path)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a snapshot from a different checkpoint")
        second = ("node-a", 133, [math.nan, -1, math.nan], [False, True, False])
        actual, expected = main.update(*second), isolated.update(*second)
        restored = restarted.update(*second)
        for key in actual:
            compare(actual[key], expected[key], atol=0, rtol=0)
            compare(actual[key], restored[key], atol=0, rtol=0)
        assert main.entities["node-a"].last_seen == (60, 133, 60)
        try:
            main.update(*second)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a duplicate stream timestamp")
        isolated.reset("node-a")
        late = ("node-a", 800, [0.2, 0, 0], [True, False, False])
        actual, expected = main.update(*late), isolated.update(*late)
        for key in actual:
            compare(actual[key], expected[key], atol=0, rtol=0)
        assert main.entities["node-a"].last_seen == (800, None, None)
    return {"entities": 2, "isolation_and_restart_bitwise": True,
            "duplicate_rejected": True, "checkpoint_mismatch_rejected": True, "gap_matches_reset": True}


@torch.no_grad()
def verify_graph(device):
    model = Mamba3SISO(32, device=device, is_outproj_norm=True).eval()
    u = torch.randn(4, 53, 32, device=device)
    _, state = model.chunk(u[:, :13])
    graph = GraphedStep(model, 4)
    graph.reset(state)
    got = torch.stack([graph(token) for token in u[:, 13:].unbind(1)], dim=1), graph.snapshot()
    expected = split_steps(model, u[:, 13:], state)
    max_abs = compare_run(got, expected, atol=0, rtol=0)
    graph.reset()
    zero_a = graph(u[:, 0])
    zero_b, _ = model.step(u[:, 0])
    compare(zero_a, zero_b, atol=0, rtol=0)
    return {"batch": 4, "steps": 40, "max_abs": max_abs, "reset_bitwise": True}


def runtime_info(device, require_p40):
    info = {"python": sys.version.split()[0], "torch": str(torch.__version__), "device": device}
    if device == "cuda":
        torch.cuda.init()
        name = torch.cuda.get_device_name()
        capability = torch.cuda.get_device_capability()
        if require_p40 and ("Tesla P40" not in name or capability != (6, 1)):
            raise RuntimeError(f"expected a Tesla P40 SM61, found {name} {capability}")
        torch.cuda.set_per_process_memory_fraction(0.125)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        info.update(gpu=name, compute_capability=list(capability), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), arch=torch.cuda.get_arch_list())
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = args.device
    report = {"runtime": runtime_info(device, require_p40=True), "upstream_revision": REVISION}
    torch.manual_seed(906)
    reference = UpstreamReference(args.upstream)
    configurations = (
        (1, 1, dict(d_state=16, headdim=16, chunk_size=7)),
        (2, 23, dict(d_state=32, headdim=16, chunk_size=8, ngroups=2, is_outproj_norm=True)),
        (3, 51, dict(d_state=32, headdim=8, chunk_size=12, ngroups=4, rope_fraction=1.0)),
    )
    report["parity"] = [verify_case(reference, device, b, n, **shape) for b, n, shape in configurations]
    report["long_replay"] = verify_long_run(reference, device)
    report["cnet_stream"] = verify_stream(device)
    if device == "cuda":
        report["cuda_graph"] = verify_graph(device)
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
