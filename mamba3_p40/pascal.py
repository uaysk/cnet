"""SM61 kernels for FP32 recurrence and tiled SSD within a chunk."""

# SPDX-License-Identifier: Apache-2.0
# CNET adapts the upstream Mamba-3 algorithms for FP32 execution on Pascal.
# See NOTICE and UPSTREAM-LICENSE for the upstream attribution and terms.

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def recurrent_step(
    X, DT, BIAS_K, BIAS_Q, NORM_K, NORM_Q, D, NORM_OUT,
    ANGLE, SSM, KEY, VALUE, OUT, NEW_ANGLE, NEW_SSM, NEW_KEY, NEW_VALUE, ELAPSED,
    H: tl.constexpr, G: tl.constexpr, N: tl.constexpr, P: tl.constexpr, R: tl.constexpr,
    WIDTH: tl.constexpr, NN: tl.constexpr, PP: tl.constexpr, EPS: tl.constexpr,
    A_FLOOR: tl.constexpr, NORMALIZE: tl.constexpr, QUANTIZE_READOUT: tl.constexpr, TIMED: tl.constexpr,
):
    program = tl.program_id(0)
    b, h = program // H, program % H
    group = h // (H // G)
    n, p = tl.arange(0, NN), tl.arange(0, PP)
    partner = n ^ 1
    source = X + b * WIDTH
    k_offset = 2 * H * P + group * N
    q_offset = k_offset + G * N
    dt_offset = 2 * H * P + 2 * G * N

    kd = tl.load(source + k_offset + n, n < N, 0)
    qd = tl.load(source + q_offset + n, n < N, 0)
    k_inv_rms = tl.rsqrt(tl.sum(kd * kd, 0) / N + EPS)
    q_inv_rms = tl.rsqrt(tl.sum(qd * qd, 0) / N + EPS)
    k = kd * k_inv_rms * tl.load(NORM_K + n, n < N, 0)
    q = qd * q_inv_rms * tl.load(NORM_Q + n, n < N, 0)
    k += tl.load(BIAS_K + h * N + n, n < N, 0)
    q += tl.load(BIAS_Q + h * N + n, n < N, 0)
    kp = tl.gather(k, partner, 0)
    qp = tl.gather(q, partner, 0)

    raw_dt = tl.load(source + dt_offset + h) + tl.load(DT + h)
    dt = tl.maximum(raw_dt, 0.0) + libdevice.log1p(tl.exp(-tl.abs(raw_dt)))
    transition_dt = dt
    if TIMED:
        elapsed = tl.load(ELAPSED + b)
        transition_dt = dt * elapsed
        dt = dt * tl.minimum(elapsed, 1.0)
    raw_a = tl.load(source + dt_offset + H + h)
    rate = tl.maximum(raw_a, 0.0) + 1.0 / (1.0 - tl.minimum(raw_a, 0.0))
    alpha = tl.exp(-tl.maximum(rate, A_FLOOR) * transition_dt)
    trap = tl.sigmoid(tl.load(source + dt_offset + 2 * H + h))

    pair = n // 2
    angle = tl.load(ANGLE + program * R + pair, pair < R, 0)
    raw_angle = tl.load(source + dt_offset + 3 * H + pair, pair < R, 0)
    angle += (3.141592653589793 * libdevice.tanh(raw_angle)) * transition_dt
    angle -= 6.283185307179586 * tl.floor(angle / 6.283185307179586)
    tl.store(NEW_ANGLE + program * R + pair, angle, (pair < R) & (n % 2 == 0))
    sine = tl.where(n % 2 == 0, -tl.sin(angle), tl.sin(angle))
    cosine = tl.cos(angle)
    q = tl.where(pair < R, q * cosine + qp * sine, q)
    k = tl.where(pair < R, k * cosine + kp * sine, k)

    value = tl.load(source + H * P + h * P + p, p < P, 0)
    z = tl.load(source + h * P + p, p < P, 0)
    old_v = tl.load(VALUE + program * P + p, p < P, 0)
    old_k = tl.load(KEY + program * N + n, n < N, 0)
    matrix_idx = program * P * N + p[:, None] * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    old_ssm = tl.load(SSM + matrix_idx, mask, 0)
    previous = old_ssm + (dt * (1.0 - trap) * old_v)[:, None] * old_k[None, :]
    matrix = alpha * previous + (dt * trap * value)[:, None] * k[None, :]
    if QUANTIZE_READOUT:
        qi, qs = _pack_rows(q[None, :], 1, NN)
        si, ss = _pack_rows(matrix, PP, NN)
        dot = tl.sum(_dp4a(si, qi), 1).to(tl.float32) * ss * tl.sum(qs, 0)
    else:
        dot = tl.sum(matrix * q[None, :], 1)
    y = dot + tl.load(D + h) * value
    if NORMALIZE:
        norm = tl.rsqrt(tl.sum(tl.where(p < P, y * y, 0.0), 0) / P + EPS)
        y = y * norm * tl.load(NORM_OUT + h * P + p, p < P, 0)
    y = y * (z * tl.sigmoid(z))
    tl.store(OUT + program * P + p, y, p < P)
    tl.store(NEW_SSM + matrix_idx, matrix, mask)
    tl.store(NEW_KEY + program * N + n, k, n < N)
    tl.store(NEW_VALUE + program * P + p, value, p < P)


@triton.jit
def recurrent_mimo_step(
    X, DT, BIAS_K, BIAS_Q, NORM_K, NORM_Q, D, NORM_OUT, MX, MZ, MO,
    ANGLE, SSM, KEY, VALUE, OUT, NEW_ANGLE, NEW_SSM, NEW_KEY, NEW_VALUE, ELAPSED,
    H: tl.constexpr, G: tl.constexpr, N: tl.constexpr, P: tl.constexpr, A: tl.constexpr,
    R: tl.constexpr, WIDTH: tl.constexpr, NN: tl.constexpr, PP: tl.constexpr,
    EPS: tl.constexpr, A_FLOOR: tl.constexpr, NORMALIZE: tl.constexpr, TIMED: tl.constexpr,
):
    program = tl.program_id(0)
    b, h = program // H, program % H
    group = h // (H // G)
    r, n, p = tl.arange(0, R), tl.arange(0, NN), tl.arange(0, PP)
    source = X + b * WIDTH
    bc = 2 * H * P + (r[:, None] * G + group) * N + n[None, :]
    kd = tl.load(source + bc, n[None, :] < N, 0)
    qd = tl.load(source + bc + R * G * N, n[None, :] < N, 0)
    bias = (h * R + r[:, None]) * N + n[None, :]
    k = kd * tl.rsqrt(tl.sum(kd * kd, 1) / N + EPS)[:, None] * tl.load(NORM_K + n, n < N, 0)[None, :]
    q = qd * tl.rsqrt(tl.sum(qd * qd, 1) / N + EPS)[:, None] * tl.load(NORM_Q + n, n < N, 0)[None, :]
    k += tl.load(BIAS_K + bias, n[None, :] < N, 0)
    q += tl.load(BIAS_Q + bias, n[None, :] < N, 0)
    dt_offset = 2 * H * P + 2 * R * G * N
    raw_dt = tl.load(source + dt_offset + h) + tl.load(DT + h)
    dt = tl.maximum(raw_dt, 0.0) + libdevice.log1p(tl.exp(-tl.abs(raw_dt)))
    transition_dt = dt
    if TIMED:
        elapsed = tl.load(ELAPSED + b)
        transition_dt = dt * elapsed
        dt = dt * tl.minimum(elapsed, 1.0)
    raw_a = tl.load(source + dt_offset + H + h)
    rate = tl.maximum(raw_a, 0.0) + 1.0 / (1.0 - tl.minimum(raw_a, 0.0))
    alpha = tl.exp(-tl.maximum(rate, A_FLOOR) * transition_dt)
    trap = tl.sigmoid(tl.load(source + dt_offset + 2 * H + h))
    pair = n // 2
    angle = tl.load(ANGLE + program * A + pair, pair < A, 0)
    raw_angle = tl.load(source + dt_offset + 3 * H + pair, pair < A, 0)
    angle += (3.141592653589793 * libdevice.tanh(raw_angle)) * transition_dt
    angle -= 6.283185307179586 * tl.floor(angle / 6.283185307179586)
    tl.store(NEW_ANGLE + program * A + pair, angle, (pair < A) & (n % 2 == 0))
    sine = tl.where(n % 2 == 0, -tl.sin(angle), tl.sin(angle))
    cosine = tl.cos(angle)
    partner = tl.broadcast_to((n ^ 1)[None, :], (R, NN))
    q = tl.where(pair[None, :] < A, q * cosine[None, :] + tl.gather(q, partner, 1) * sine[None, :], q)
    k = tl.where(pair[None, :] < A, k * cosine[None, :] + tl.gather(k, partner, 1) * sine[None, :], k)
    out_rank = (h * R + r[:, None]) * P + p[None, :]
    value = tl.load(source + H * P + h * P + p, p < P, 0)[None, :] * tl.load(MX + out_rank, p[None, :] < P, 0)
    z = tl.load(source + h * P + p, p < P, 0)[None, :] * tl.load(MZ + out_rank, p[None, :] < P, 0)
    vi = (program * R + r[:, None]) * P + p[None, :]
    ki = (program * R + r[:, None]) * N + n[None, :]
    old_v = tl.load(VALUE + vi, p[None, :] < P, 0)
    old_k = tl.load(KEY + ki, n[None, :] < N, 0)
    update = tl.sum((dt * trap * value)[:, :, None] * k[:, None, :], 0)
    previous = tl.sum((dt * (1.0 - trap) * old_v)[:, :, None] * old_k[:, None, :], 0)
    mx = program * P * N + p[:, None] * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    matrix = alpha * (tl.load(SSM + mx, mask, 0) + previous) + update
    y = tl.sum(matrix[None, :, :] * q[:, None, :], 2) + tl.load(D + h) * value
    if NORMALIZE:
        norm = tl.rsqrt(tl.sum(tl.where(p[None, :] < P, y * y, 0.0), 1) / P + EPS)
        y = y * norm[:, None] * tl.load(NORM_OUT + h * P + p, p < P, 0)[None, :]
    y = y * z * tl.sigmoid(z) * tl.load(MO + out_rank, p[None, :] < P, 0)
    tl.store(OUT + program * P + p, tl.sum(y, 0), p < P)
    tl.store(NEW_SSM + mx, matrix, mask)
    tl.store(NEW_KEY + ki, k, n[None, :] < N)
    tl.store(NEW_VALUE + vi, value, p[None, :] < P)


@triton.jit
def _decay_rows(A, OUT, LENGTH: tl.constexpr, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)
    query = (tl.program_id(1) * ROWS + tl.arange(0, ROWS))[:, None]
    src = tl.arange(0, WIDTH)[None, :]
    a = tl.load(A + row * LENGTH + src + 1, (query < LENGTH) & (src < query), 0)
    interval = tl.associative_scan(a, 1, _add_fp32, reverse=True)
    tl.store(OUT + (row * LENGTH + query) * LENGTH + src,
             tl.where(src <= query, tl.exp(interval), 0.0), (query < LENGTH) & (src < LENGTH))


@triton.jit
def _add_fp32(left, right):
    return left + right


@triton.jit
def _decay_adjoint_rows(GRAD, WEIGHT, OUT, LENGTH: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    positions = tl.arange(0, WIDTH)
    query, src = positions[:, None], positions[None, :]
    index = (row * LENGTH + query) * LENGTH + src - 1
    include = (query < LENGTH) & (src > 0) & (src <= query)
    grad = tl.load(GRAD + index, include, 0)
    weight = tl.load(WEIGHT + index, include, 0)
    # a[k] affects every causal pair s < k <= t. Scan over sources first,
    # then reduce over queries in the same CTA without a global scratch matrix.
    summed = tl.associative_scan(grad * weight, 1, _add_fp32)
    adjoint = tl.sum(tl.where(include, summed, 0.0), 0)
    tl.store(OUT + row * LENGTH + positions, adjoint, positions < LENGTH)


class DecayMatrix(torch.autograd.Function):
    """Stable FP32 causal intervals and the SSD decay adjoint on SM61."""

    @staticmethod
    def forward(ctx, a):
        a = a.contiguous()
        length = a.size(-1)
        width = triton.next_power_of_2(length)
        rows = min(width, 8)
        weights = a.new_empty((*a.shape, length))
        _decay_rows[(a.numel() // length, triton.cdiv(length, rows))](
            a, weights, length, width, rows, num_warps=4 if width >= 16 else 1)
        ctx.save_for_backward(weights)
        return weights

    @staticmethod
    def backward(ctx, gradient):
        weight, = ctx.saved_tensors
        length = weight.size(-1)
        width = triton.next_power_of_2(length)
        output = weight.new_empty(weight.shape[:-1])
        _decay_adjoint_rows[(weight.numel() // (length * length),)](
            gradient.contiguous(), weight, output, length, width, num_warps=4 if width >= 16 else 1)
        return output


@triton.jit
def _signed_byte(value, inv_scale):
    rounded = libdevice.rint(value * inv_scale).to(tl.int32)
    return tl.maximum(-127, tl.minimum(127, rounded)) & 255


@triton.jit
def _pack_rows(inputs, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    max_abs = tl.max(tl.abs(inputs), 1)
    scale = tl.where(max_abs == 0.0, 1.0, max_abs / 127.0)
    inverse = tl.div_rn(1.0, scale)[:, None]
    start = tl.broadcast_to(tl.arange(0, WIDTH // 4)[None, :] * 4, (ROWS, WIDTH // 4))
    packed = _signed_byte(tl.gather(inputs, start, 1), inverse)
    packed |= _signed_byte(tl.gather(inputs, start + 1, 1), inverse) << 8
    packed |= _signed_byte(tl.gather(inputs, start + 2, 1), inverse) << 16
    packed |= _signed_byte(tl.gather(inputs, start + 3, 1), inverse) << 24
    return packed, scale


@triton.jit
def _dp4a(a, b):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;", constraints="=r,r,r", args=(a, b),
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def boundary_product(
    A, B, OUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    QM: tl.constexpr, QN: tl.constexpr, KK: tl.constexpr,
):
    group = tl.program_id(0)
    i = tl.program_id(1) * QM + tl.arange(0, QM)
    j = tl.program_id(2) * QN + tl.arange(0, QN)
    k = tl.arange(0, KK)
    a = tl.load(A + (group * M + i[:, None]) * K + k[None, :],
                (i[:, None] < M) & (k[None, :] < K), 0)
    b = tl.load(B + (group * N + j[:, None]) * K + k[None, :],
                (j[:, None] < N) & (k[None, :] < K), 0)
    ap, sa = _pack_rows(a, QM, KK)
    bp, sb = _pack_rows(b, QN, KK)
    dots = tl.sum(_dp4a(ap[:, None, :], bp[None, :, :]), 2).to(tl.float32)
    result = dots * sa[:, None] * sb[None, :]
    tl.store(OUT + (group * M + i[:, None]) * N + j[None, :], result,
             (i[:, None] < M) & (j[None, :] < N))


def dp4a_product(lhs, rhs):
    """Optional signed INT8 batched matmul with FP32 dequantized output."""
    rows, inner = lhs.shape[-2:]
    columns = rhs.size(-1)
    groups = lhs.numel() // (rows * inner)
    output = torch.empty((*lhs.shape[:-1], columns), dtype=lhs.dtype, device=lhs.device)
    with torch.cuda.device(lhs.device):
        boundary_product[(groups, triton.cdiv(rows, 4), triton.cdiv(columns, 8))](
            lhs.contiguous(), rhs.transpose(-2, -1).contiguous(), output, rows, columns, inner,
            4, 8, max(4, triton.next_power_of_2(inner)), num_warps=4,
        )
    return output


@triton.jit
def quantize_linear_rows(X, OUT, SCALE, K: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    value = tl.load(X + row * K + col, col < K, 0)
    maximum = tl.max(tl.abs(value), 0)
    scale = tl.where(maximum > 0, maximum / 127.0, 1.0)
    rounded = libdevice.rint(value * tl.div_rn(1.0, scale))
    quantized = tl.maximum(-127.0, tl.minimum(127.0, rounded)).to(tl.int8)
    tl.store(OUT + row * K + col, quantized, col < K)
    tl.store(SCALE + row, scale)


@triton.jit
def dequantize_linear_rows(DOTS, ROW_SCALE, WEIGHT_SCALE, BIAS, OUT, COUNT: tl.constexpr,
                           N: tl.constexpr, WIDTH: tl.constexpr, WITH_BIAS: tl.constexpr):
    offset = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    valid = offset < COUNT
    dots = tl.load(DOTS + offset, valid, 0).to(tl.float32)
    activation = tl.load(ROW_SCALE + offset // N, valid, 0)
    weight = tl.load(WEIGHT_SCALE + offset % N, valid, 0)
    value = dots * activation * weight
    if WITH_BIAS:
        value += tl.load(BIAS + offset % N, valid, 0)
    tl.store(OUT + offset, value, valid)


def quantized_linear(mm, inputs, weights, weight_scale, bias):
    rows, width = inputs.shape
    cols = weights.size(0)
    inputs_int = torch.empty((rows, width), dtype=torch.int8, device=inputs.device)
    in_scale = torch.empty((rows,), dtype=inputs.dtype, device=inputs.device)
    output = torch.empty((rows, cols), dtype=inputs.dtype, device=inputs.device)
    with torch.cuda.device(inputs.device):
        quantize_linear_rows[(rows,)](inputs, inputs_int, in_scale, width, triton.next_power_of_2(width), num_warps=2)
        dots = mm(inputs_int, weights)
        dequantize_linear_rows[(triton.cdiv(rows * cols, 256),)](
            dots, in_scale, weight_scale, in_scale if bias is None else bias, output,
            rows * cols, cols, 256, bias is not None, num_warps=4,
        )
    return output


@triton.jit
def prepack_chunk(
    Q, K, V, IQ, IK, IV, SQ, SK, SV,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
    VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
    H: tl.constexpr, T: tl.constexpr, N: tl.constexpr, P: tl.constexpr,
    TT: tl.constexpr, NN: tl.constexpr, QUANT: tl.constexpr,
):
    head, vector = tl.program_id(0), tl.program_id(1)
    b, h = head // H, head % H
    if QUANT == 1 or vector < T:
        n = tl.arange(0, NN)
        q = tl.load(Q + b * QS0 + h * QS1 + vector * QS2 + n, n < N, 0)
        k = tl.load(K + b * KS0 + h * KS1 + vector * KS2 + n, n < N, 0)
        qi, qs = _pack_rows(q[None, :], 1, NN)
        ki, ks = _pack_rows(k[None, :], 1, NN)
        row = head * T + vector
        offsets = row * (NN // 4) + tl.arange(0, NN // 4)
        tl.store(IQ + offsets, tl.reshape(qi, (NN // 4,)))
        tl.store(IK + offsets, tl.reshape(ki, (NN // 4,)))
        tl.store(SQ + row, tl.sum(qs, 0))
        tl.store(SK + row, tl.sum(ks, 0))
    else:
        j = tl.arange(0, TT)
        v = tl.load(V + b * VS0 + h * VS1 + j * VS2 + (vector - T), j < T, 0)
        # A scale shared by the full chunk would make past outputs depend on
        # future values. Use one scale per four consecutive values instead.
        vi, vs = _pack_rows(tl.reshape(v, (TT // 4, 4)), TT // 4, 4)
        row = head * P + (vector - T)
        positions = row * (TT // 4) + tl.arange(0, TT // 4)
        tl.store(IV + positions, tl.reshape(vi, (TT // 4,)))
        tl.store(SV + positions, vs)


@triton.jit
def chunk_values(
    Q, K, V, A, OUT, IQ, IK, IV, SQ, SK, SV,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
    VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
    AS0: tl.constexpr, AS1: tl.constexpr, AS2: tl.constexpr,
    H: tl.constexpr, T: tl.constexpr, N: tl.constexpr, P: tl.constexpr,
    QR: tl.constexpr, TT: tl.constexpr, NN: tl.constexpr, PP: tl.constexpr,
    QUANT: tl.constexpr, PREPACKED: tl.constexpr,
):
    head = tl.program_id(0)
    b, h = head // H, head % H
    i = tl.program_id(1) * QR + tl.arange(0, QR)
    j, n, p = tl.arange(0, TT), tl.arange(0, NN), tl.arange(0, PP)
    qb = tl.load(Q + b * QS0 + h * QS1 + i[:, None] * QS2 + n[None, :],
                 (i[:, None] < T) & (n[None, :] < N), 0)
    if not PREPACKED:
        kb = tl.load(K + b * KS0 + h * KS1 + j[:, None] * KS2 + n[None, :],
                     (j[:, None] < T) & (n[None, :] < N), 0)
    v = tl.load(V + b * VS0 + h * VS1 + j[:, None] * VS2 + p[None, :],
                (j[:, None] < T) & (p[None, :] < P), 0)

    if QUANT:
        if PREPACKED:
            word = tl.arange(0, NN // 4)
            qi = tl.load(IQ + (head * T + i[:, None]) * (NN // 4) + word[None, :], i[:, None] < T, 0)
            ki = tl.load(IK + (head * T + j[:, None]) * (NN // 4) + word[None, :], j[:, None] < T, 0)
            qscale = tl.load(SQ + head * T + i, i < T, 0)
            kscale = tl.load(SK + head * T + j, j < T, 0)
        else:
            qi, qscale = _pack_rows(qb, QR, NN)
            ki, kscale = _pack_rows(kb, TT, NN)
        qk = tl.sum(_dp4a(qi[:, None, :], ki[None, :, :]), 2).to(tl.float32)
        qk = qk * qscale[:, None] * kscale[None, :]
    else:
        qk = tl.sum(qb[:, None, :] * kb[None, :, :], 2)

    a = tl.load(A + b * AS0 + h * AS1 + (j + 1) * AS2, j + 1 < T, 0)
    interval = tl.cumsum(tl.where(j[None, :] < i[:, None], a[None, :], 0.0), 1, reverse=True)
    # The caller computes the diagonal with the current trapezoid weight only.
    weight = tl.where(j[None, :] < i[:, None], qk * tl.exp(interval), 0.0)
    if QUANT == 2:
        # Use DP4A only on complete groups strictly before the query. Compute
        # the incomplete group in FP32 to preserve causality.
        wi, wscale = _pack_rows(weight, QR, TT)
        word = tl.arange(0, TT // 4)
        if PREPACKED:
            idx = (head * P + p[:, None]) * (TT // 4) + word[None, :]
            vi = tl.load(IV + idx, p[:, None] < P, 0)
            vscale = tl.load(SV + idx, p[:, None] < P, 0)
        else:
            vi, vscale = _pack_rows(tl.reshape(tl.trans(v), (PP * (TT // 4), 4)), PP * (TT // 4), 4)
            vi, vscale = tl.reshape(vi, (PP, TT // 4)), tl.reshape(vscale, (PP, TT // 4))
        dots = _dp4a(wi[:, None, :], vi[None, :, :]).to(tl.float32)
        complete = (word[None, :] * 4 + 3) < i[:, None]
        y = tl.sum(tl.where(complete[:, None, :], dots * vscale[None, :, :], 0.0), 2) * wscale[:, None]
        last = tl.where(j[None, :] // 4 == i[:, None] // 4, weight, 0.0)
        y += tl.sum(last[:, :, None] * v[None, :, :], 1)
    else:
        y = tl.sum(weight[:, :, None] * v[None, :, :], 1)
    tl.store(OUT + (head * T + i[:, None]) * P + p[None, :], y,
             (i[:, None] < T) & (p[None, :] < P))


def strict_causal_decay(a):
    indices = torch.arange(a.size(-1), device=a.device)
    lower = indices[:, None] > indices[None, :]
    intervals = a.unsqueeze(-1).masked_fill(~lower, 0).cumsum(-2)
    return intervals.masked_fill(~lower, -torch.inf).exp(), lower


def torch_chunk_values(q, k, v, a):
    transition, _ = strict_causal_decay(a)
    return ((q @ k.transpose(-2, -1)) * transition) @ v


def tiled_chunk_values(q, k, v, a, query_rows, quant, warps, packing="tile"):
    batch, heads, length, width = q.shape
    v_width = v.size(-1)
    output = torch.empty((batch, heads, length, v_width), dtype=q.dtype, device=q.device)
    tt, nn = (max(4, triton.next_power_of_2(x)) for x in (length, width))
    qkv_strides = (*q.stride()[:3], *k.stride()[:3], *v.stride()[:3])
    packed = quant > 0 and packing == "chunk"
    with torch.cuda.device(q.device):
        buffers = (q,) * 6
        if packed:
            groups = batch * heads
            iq = torch.empty((groups, length, nn // 4), dtype=torch.int32, device=q.device)
            ik = torch.empty_like(iq)
            sq = torch.empty((groups, length), dtype=torch.float32, device=q.device)
            sk = torch.empty_like(sq)
            iv, sv = iq, sq
            if quant == 2:
                iv = torch.empty((groups, v_width, tt // 4), dtype=torch.int32, device=q.device)
                sv = torch.empty((groups, v_width, tt // 4), dtype=torch.float32, device=q.device)
            buffers = iq, ik, iv, sq, sk, sv
            prepack_chunk[(groups, length + (v_width if quant == 2 else 0))](
                q, k, v, *buffers, *qkv_strides, heads, length, width, v_width, tt, nn, quant, num_warps=2,
            )
        chunk_values[(batch * heads, triton.cdiv(length, query_rows))](
            q, k, v, a, output, *buffers, *qkv_strides, *a.stride(), heads, length, width, v_width,
            query_rows, tt, nn, triton.next_power_of_2(v_width), quant, packed,
            num_warps=warps, enable_fp_fusion=False,
        )
    return output


class TiledChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, query_rows, warps):
        ctx.save_for_backward(q, k, v, a)
        return tiled_chunk_values(q, k, v, a, query_rows, 0, warps)

    @staticmethod
    def backward(ctx, gradient):
        # Recompute the tiles during backward, without storing an attention matrix.
        q, k, v, a = ctx.saved_tensors
        transition, lower = strict_causal_decay(a)
        scores = q @ k.transpose(-2, -1)
        weighted_grad = (gradient @ v.transpose(-2, -1)) * transition
        dv = (scores * transition).transpose(-2, -1) @ gradient
        dq = weighted_grad @ k
        dk = weighted_grad.transpose(-2, -1) @ q
        # a[t] contributes to intervals with j < t <= i.
        interval_grad = (weighted_grad * scores).flip(-2).cumsum(-2).flip(-2)
        da = interval_grad.masked_fill(~lower, 0).sum(-1)
        return dq, dk, dv, da, None, None
