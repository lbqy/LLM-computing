"""Unfused Triton baseline: QK^T -> row softmax -> PV.

The two materialized [B,H,L,S] matrices deliberately expose the I/O avoided
by the fused implementation. This remains a custom kernel implementation;
PyTorch is used only to allocate storage.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def score_kernel(
    Q, K, Z, L: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    head = tl.program_id(2)
    dim_tile = tl.arange(0, BD)
    scores = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, D, BD):
        dim = start + dim_tile
        q = tl.load(
            Q + head * L * D + row[:, None] * D + dim[None, :],
            (row[:, None] < L) & (dim[None, :] < D), other=0,
        )
        k = tl.load(
            K + head * S * D + col[None, :] * D + dim[:, None],
            (col[None, :] < S) & (dim[:, None] < D), other=0,
        )
        scores = tl.dot(q, k, scores, input_precision="tf32x3")
    scores = scores * SCALE
    tl.store(
        Z + head * L * S + row[:, None] * S + col[None, :], scores,
        (row[:, None] < L) & (col[None, :] < S),
    )


@triton.jit
def softmax_kernel(Z, P, S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(Z + row * S + col, col < S, other=-float("inf"))
    ex = tl.exp(x - tl.max(x, axis=0))
    probability = ex / tl.sum(ex, axis=0)
    tl.store(P + row * S + col, probability, col < S)


@triton.jit
def value_kernel(
    P, V, O, L: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    dim = tl.program_id(1) * BN + tl.arange(0, BN)
    head = tl.program_id(2)
    key_row = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, S, BK):
        col = start + key_row
        p = tl.load(
            P + head * L * S + row[:, None] * S + col[None, :],
            (row[:, None] < L) & (col[None, :] < S), other=0,
        )
        v = tl.load(
            V + head * S * D + col[:, None] * D + dim[None, :],
            (col[:, None] < S) & (dim[None, :] < D), other=0,
        )
        acc = tl.dot(p, v, acc, input_precision="tf32x3")
    tl.store(
        O + head * L * D + row[:, None] * D + dim[None, :], acc,
        (row[:, None] < L) & (dim[None, :] < D),
    )


def launch(q, k, v, o, scale):
    batch, heads, length, dim = q.shape
    size = k.shape[-2]
    if q.numel() == 0:
        return o
    if size == 0:
        # The reduction loop is empty, so this writes zeros without reading P.
        value_kernel[(triton.cdiv(length, 32), triton.cdiv(dim, 64), batch * heads)](
            q, v, o, length, size, dim, 32, 64, 32, num_warps=4, num_stages=2,
        )
        return o
    scores = torch.empty((batch, heads, length, size), device=q.device, dtype=torch.float32)
    probabilities = torch.empty_like(scores, dtype=q.dtype)
    score_kernel[(triton.cdiv(length, 32), triton.cdiv(size, 64), batch * heads)](
        q, k, scores, length, size, dim, scale,
        32, 64, min(64, max(16, triton.next_power_of_2(dim))), num_warps=4, num_stages=2,
    )
    softmax_kernel[(batch * heads * length,)](
        scores, probabilities, size, triton.next_power_of_2(size),
        num_warps=4 if size <= 2048 else 8,
    )
    value_kernel[(triton.cdiv(length, 32), triton.cdiv(dim, 64), batch * heads)](
        probabilities, v, o, length, size, dim, 32, 64, 32,
        num_warps=4, num_stages=2,
    )
    return o
