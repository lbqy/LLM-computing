"""Decode attention over a separate cache and one new token.

The baseline streams the complete cache in one program per (batch, head).
The optimized path splits long caches over programs, then combines their
unnormalized output, maximum and denominator with a stable softmax reduction.
Neither path materializes concatenated K/V or a full score vector.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _partial_attention(
    Q, K, V, PAST_K, PAST_V, O, PARTIAL, MAXIMUM, DENOMINATOR,
    scale,
    T: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    PARTITION: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0)
    split = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    q = tl.load(Q + head * D + d, d < D, other=0).to(tl.float32)
    new_k = tl.load(K + head * D + d, d < D, other=0).to(tl.float32)
    new_v = tl.load(V + head * D + d, d < D, other=0).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    accumulator = tl.zeros((BLOCK_D,), tl.float32)
    begin = split * PARTITION
    end = tl.minimum(begin + PARTITION, T + 1)

    for start in range(begin, end, BLOCK_N):
        n = start + tl.arange(0, BLOCK_N)
        cache_offsets = head * T * D + n[:, None] * D + d[None, :]
        cache_mask = (n[:, None] < T) & (n[:, None] < end) & (d[None, :] < D)
        k = tl.load(PAST_K + cache_offsets, cache_mask, other=0).to(tl.float32)
        v = tl.load(PAST_V + cache_offsets, cache_mask, other=0).to(tl.float32)
        # Only the final logical cache entry comes from the new-token tensors.
        k = tl.where(n[:, None] == T, new_k[None, :], k)
        v = tl.where(n[:, None] == T, new_v[None, :], v)
        scores = tl.sum(k * q[None, :], axis=1) * (scale * 1.4426950408889634)
        scores = tl.where(n < end, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=0))
        correction = tl.exp2(maximum - next_maximum)
        probabilities = tl.exp2(scores - next_maximum)
        denominator = denominator * correction + tl.sum(probabilities, axis=0)
        accumulator = accumulator * correction + tl.sum(probabilities[:, None] * v, axis=0)
        maximum = next_maximum

    if SPLITS == 1:
        tl.store(O + head * D + d, accumulator / denominator, d < D)
    else:
        partial_id = head * SPLITS + split
        tl.store(PARTIAL + partial_id * D + d, accumulator, d < D)
        tl.store(MAXIMUM + partial_id, maximum)
        tl.store(DENOMINATOR + partial_id, denominator)


@triton.jit
def _merge_partials(
    PARTIAL, MAXIMUM, DENOMINATOR, O,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0)
    s = tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    ids = head * SPLITS + s
    maxima = tl.load(MAXIMUM + ids, s < SPLITS, other=-float("inf"))
    denominators = tl.load(DENOMINATOR + ids, s < SPLITS, other=0)
    weights = tl.exp2(maxima - tl.max(maxima, axis=0))
    partials = tl.load(
        PARTIAL + ids[:, None] * D + d[None, :],
        (s[:, None] < SPLITS) & (d[None, :] < D), other=0,
    )
    denominator = tl.sum(denominators * weights, axis=0)
    result = tl.sum(partials * weights[:, None], axis=0) / denominator
    tl.store(O + head * D + d, result, d < D)


def configuration(heads, length, dimension, baseline=False, split_size=None, block_n=None):
    """Small deterministic policy; explicit overrides support controlled ablations.

    ``length`` is T + 1. ``split_size`` is the logical number of cache entries
    handled by one program; values >= length select a single program per head.
    No runtime search or autotuning is performed.
    """
    if baseline:
        return length, 1, 64
    if block_n is None:
        block_n = 128 if dimension <= 128 else 64
    if split_size is None:
        target_splits = max(1, min(128, triton.cdiv(512, heads)))
        if length < 512 or target_splits == 1:
            split_size = length
        else:
            # Base partition size on the historical cache; the extra new token
            # must not double the power-of-two partition at exact boundaries.
            split_size = max(256, triton.next_power_of_2(triton.cdiv(length - 1, target_splits)))
    if split_size < 1 or block_n < 1 or block_n & (block_n - 1):
        raise ValueError("split_size must be positive and block_n must be a positive power of two")
    # Boundaries are independent of BLOCK_N; masks also protect partition tails.
    return split_size, triton.cdiv(length, split_size), block_n


def launch(q, k, v, past_k, past_v, o, scale, baseline=False, *, split_size=None, block_n=None):
    """Write attention into ``o``; tensors must have the validated public layout."""
    heads = q.shape[0] * q.shape[1]
    dimension = q.shape[-1]
    cache_length = past_k.shape[-2]
    partition, splits, tile_n = configuration(
        heads, cache_length + 1, dimension, baseline, split_size, block_n,
    )
    tile_d = triton.next_power_of_2(dimension)
    if splits == 1:
        # These three pointers are compile-time dead in the single-partition path.
        partial, maximum, denominator = o, o, o
    else:
        partial = torch.empty((heads, splits, dimension), device=q.device, dtype=torch.float32)
        maximum = torch.empty((heads, splits), device=q.device, dtype=torch.float32)
        denominator = torch.empty_like(maximum)
    _partial_attention[(heads, splits)](
        q, k, v, past_k, past_v, o, partial, maximum, denominator,
        scale, cache_length, dimension, splits, partition, tile_n, tile_d,
        num_warps=4, num_stages=1,
    )
    if splits > 1:
        _merge_partials[(heads,)](
            partial, maximum, denominator, o,
            dimension, splits, triton.next_power_of_2(splits), tile_d,
            num_warps=4, num_stages=1,
        )
    return o
