"""Fused, non-causal attention with an online softmax.

Each program owns a tile of query rows and streams over all key/value tiles.
The running numerator, denominator and row maximum stay on chip: no L x S
attention matrix is allocated. All reductions and dot accumulators use FP32.
"""

import triton
import triton.language as tl


@triton.jit
def kernel(
    Q, K, V, O,
    L: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    dim = tl.arange(0, BLOCK_D)
    col = tl.arange(0, BLOCK_N)

    q = tl.load(
        Q + head * L * D + row[:, None] * D + dim[None, :],
        mask=(row[:, None] < L) & (dim[None, :] < D), other=0,
    )
    maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    denominator = tl.full((BLOCK_M,), 0.0, tl.float32)
    numerator = tl.full((BLOCK_M, BLOCK_D), 0.0, tl.float32)

    for start in range(0, S, BLOCK_N):
        key_row = start + col
        k = tl.load(
            K + head * S * D + dim[:, None] + key_row[None, :] * D,
            mask=(dim[:, None] < D) & (key_row[None, :] < S), other=0,
        )
        # tf32x3 retains FP32-input accuracy; it is ignored for FP16/BF16.
        scores = tl.dot(q, k, input_precision="tf32x3") * (SCALE * 1.4426950408889634)
        scores = tl.where(key_row[None, :] < S, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        correction = tl.exp2(maximum - new_maximum)
        probability = tl.exp2(scores - new_maximum[:, None])
        denominator = denominator * correction + tl.sum(probability, axis=1)
        numerator = numerator * correction[:, None]
        v = tl.load(
            V + head * S * D + key_row[:, None] * D + dim[None, :],
            mask=(key_row[:, None] < S) & (dim[None, :] < D), other=0,
        )
        numerator = tl.dot(
            probability.to(v.dtype), v, numerator, input_precision="tf32x3",
        )
        maximum = new_maximum

    result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        O + head * L * D + row[:, None] * D + dim[None, :], result,
        mask=(row[:, None] < L) & (dim[None, :] < D),
    )


def configuration(length, dim):
    """Bounded launch heuristics; no per-case autotuning is necessary."""
    if length <= 32:
        return (16, 32, 4, 2)
    if dim <= 64:
        if length >= 512:
            return (128, 64, 4, 3)
        return (64, 64, 4, 3)
    if dim <= 128:
        if length >= 512:
            return (128, 64, 8, 3)
        return (32, 64, 4, 3)
    return (32, 32, 4, 2)


def launch(q, k, v, o, scale, baseline=False, config=None):
    """Launch into ``o``; tensors must have contiguous [B,H,L,D] layout.

    ``config=(query_tile, key_tile, warps, stages)`` is an explicit hook for
    reproducible tuning experiments. The public adapter uses the heuristic.
    """
    # Very wide heads would exceed shared-memory limits in the fused tile.
    # The tiled three-kernel path handles those shapes without a fixed D cap.
    if baseline or q.shape[-1] > 256:
        from .prefill_baseline import launch as launch_baseline
        return launch_baseline(q, k, v, o, scale)
    batch, heads, length, dim = q.shape
    if q.numel() == 0:
        return o
    block_m, block_n, warps, stages = config or configuration(length, dim)
    kernel[(triton.cdiv(length, block_m), batch * heads)](
        q, k, v, o, length, k.shape[-2], dim, scale,
        block_m, block_n, max(16, triton.next_power_of_2(dim)),
        num_warps=warps, num_stages=stages,
    )
    return o
