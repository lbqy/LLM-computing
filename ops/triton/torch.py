"""Validated adapters for non-causal attention; inputs use contiguous BHLD layout."""
import math
import torch
from .kernels.scaled_dot_product_attention_prefill import launch as _prefill
from .kernels.scaled_dot_product_attention_decode import launch as _decode


def _validate(q, *others):
    if q.ndim != 4 or q.shape[-1] < 1 or min(q.shape[:2]) < 1:
        raise ValueError('Expected [B,H,L,D] with positive B, H, D')
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError('Expected CUDA float16, bfloat16 or float32 inputs')
    for tensor in (q, *others):
        if tensor.ndim != 4 or tensor.device != q.device or tensor.dtype != q.dtype:
            raise ValueError('All inputs must have matching device/dtype and four dimensions')
        if not tensor.is_contiguous():
            raise ValueError('The homework interface requires contiguous inputs')
        if tensor.shape[:2] != q.shape[:2] or tensor.shape[-1] != q.shape[-1]:
            raise ValueError('Batch, head count and head dimension must match')


def _scale(q, scale):
    value = 1.0 / math.sqrt(q.shape[-1]) if scale is None else float(scale)
    if not math.isfinite(value):
        raise ValueError('scale must be finite')
    return value


def _run_prefill(q, k, v, scale, baseline):
    _validate(q, k, v)
    if k.shape != v.shape:
        raise ValueError('K and V shapes must match')
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        return _prefill(q, k, v, out, _scale(q, scale), baseline=baseline)


def _run_decode(q, k, v, past_k, past_v, scale, baseline):
    _validate(q, k, v, past_k, past_v)
    if q.shape[-2] != 1 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError('Decode Q/K/V must all have shape [B,H,1,D]')
    if past_k.shape != past_v.shape:
        raise ValueError('Past K and V shapes must match')
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        return _decode(q, k, v, past_k, past_v, out, _scale(q, scale), baseline=baseline)


def scaled_dot_product_attention_prefill(q, k, v, scale=None):
    return _run_prefill(q, k, v, scale, False)


def scaled_dot_product_attention_decode(q, k, v, past_k, past_v, scale=None):
    return _run_decode(q, k, v, past_k, past_v, scale, False)


def scaled_dot_product_attention_prefill_baseline(q, k, v, scale=None):
    return _run_prefill(q, k, v, scale, True)


def scaled_dot_product_attention_decode_baseline(q, k, v, past_k, past_v, scale=None):
    return _run_decode(q, k, v, past_k, past_v, scale, True)
