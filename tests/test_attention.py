"""Correctness checks for the baseline and optimized attention implementations.

Run on the CUDA server with ``python -m pytest -q tests/test_attention.py``.
The cases are deliberately selected rather than a Cartesian product: they cover
tile tails, non-power-of-two head dimensions, scale semantics and empty caches.
"""

import importlib
import math

import pytest

torch = pytest.importorskip("torch")
from torch.nn.attention import SDPBackend, sdpa_kernel

F = torch.nn.functional
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(params=["", "_baseline"], ids=["optimized", "baseline"])
def implementations(request):
    module = importlib.import_module("ops.triton.torch")
    return (
        getattr(module, "scaled_dot_product_attention_prefill" + request.param),
        getattr(module, "scaled_dot_product_attention_decode" + request.param),
    )


def _inputs(stage, shape, dtype):
    batch, heads, length, dim = shape
    query_length = length if stage == "prefill" else 1
    q, k, v = [
        torch.randn(batch, heads, query_length, dim, dtype=dtype, device="cuda")
        for _ in range(3)
    ]
    if stage == "prefill":
        return q, k, v
    past_k, past_v = [
        torch.randn(batch, heads, length, dim, dtype=dtype, device="cuda")
        for _ in range(2)
    ]
    return q, k, v, past_k, past_v


def _references(inputs, scale):
    q, k, v = inputs[:3]
    if len(inputs) == 5:
        k = torch.cat((inputs[3], k), dim=-2)
        v = torch.cat((inputs[4], v), dim=-2)
    factor = 1 / math.sqrt(q.shape[-1]) if scale is None else scale
    scores = (q.float() @ k.float().transpose(-2, -1)) * factor
    mathematical = scores.softmax(dim=-1) @ v.float()
    # On the tested Torch 2.8 + CUDA 12.8 environment, default CUDA SDPA
    # dispatch can return NaNs for nonpositive scales despite a finite FP32
    # mathematical result. Keep testing those valid scales, but use the math
    # SDPA backend as their independent reference. The default-backend issue
    # is reproduced separately by benchmarks/check_sdpa_scale.py.
    if scale is not None and scale <= 0:
        with sdpa_kernel(SDPBackend.MATH):
            sdpa = F.scaled_dot_product_attention(q, k, v, scale=scale)
    else:
        sdpa = F.scaled_dot_product_attention(q, k, v, scale=scale)
    return mathematical, sdpa


def _check(function, inputs, scale=None):
    snapshots = tuple(x.clone() for x in inputs)
    mathematical, sdpa = _references(inputs, scale)
    actual = function(*inputs, scale=scale)
    torch.cuda.synchronize()
    assert actual.shape == inputs[0].shape
    assert actual.dtype == inputs[0].dtype
    assert actual.device == inputs[0].device
    assert torch.isfinite(actual).all().item()
    # FP32 accumulation with FP16/BF16 probabilities can differ slightly from
    # full FP32 arithmetic. These tolerances are explicit and reported.
    tolerance = {
        torch.float16: (8e-3, 2e-2),
        torch.bfloat16: (4e-2, 6e-2),
        torch.float32: (2e-3, 5e-3),
    }
    atol, rtol = tolerance[actual.dtype]
    torch.testing.assert_close(actual.float(), mathematical, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual, sdpa, atol=atol, rtol=rtol)
    for original, snapshot in zip(inputs, snapshots):
        assert torch.equal(original, snapshot), "kernel modified an input tensor"


PREFILL_CASES = [
    ((1, 1, 1, 7), torch.float16, None),
    ((2, 3, 31, 31), torch.float16, 0.0),
    ((1, 2, 32, 64), torch.float16, -0.3),
    ((1, 1, 33, 80), torch.float16, 0.2),
    ((2, 3, 127, 64), torch.float16, None),
    ((1, 2, 128, 128), torch.float16, None),
    ((1, 2, 129, 128), torch.float16, None),
    ((1, 1, 257, 160), torch.float16, None),
    ((2, 2, 513, 64), torch.float16, None),
    ((1, 2, 65, 32), torch.bfloat16, None),
    ((1, 1, 129, 80), torch.bfloat16, -0.2),
    ((1, 2, 33, 31), torch.float32, None),
    ((1, 1, 128, 64), torch.float32, 0.0),
    ((1, 1, 33, 257), torch.float16, None),
]

DECODE_CASES = [
    ((1, 1, 0, 7), torch.float16, None),
    ((2, 3, 1, 31), torch.float16, 0.0),
    ((1, 2, 31, 64), torch.float16, -0.3),
    ((1, 1, 32, 80), torch.float16, 0.2),
    ((2, 3, 33, 64), torch.float16, None),
    ((1, 2, 127, 128), torch.float16, None),
    ((1, 2, 128, 128), torch.float16, None),
    ((1, 1, 129, 160), torch.float16, None),
    ((2, 2, 1023, 64), torch.float16, None),
    ((1, 1, 1024, 64), torch.float16, None),
    ((1, 2, 4097, 64), torch.float16, None),
    ((1, 2, 65, 32), torch.bfloat16, None),
    ((1, 1, 129, 80), torch.bfloat16, -0.2),
    ((1, 2, 33, 31), torch.float32, None),
    ((1, 1, 128, 64), torch.float32, 0.0),
    ((1, 1, 513, 64), torch.float16, None),
    ((1, 1, 1025, 80), torch.float16, None),
    ((1, 1, 129, 257), torch.float16, None),
]


@pytest.mark.parametrize("shape,dtype,scale", PREFILL_CASES)
def test_prefill(implementations, shape, dtype, scale):
    torch.manual_seed(2026)
    _check(implementations[0], _inputs("prefill", shape, dtype), scale)


@pytest.mark.parametrize("shape,dtype,scale", DECODE_CASES)
def test_decode(implementations, shape, dtype, scale):
    torch.manual_seed(2026)
    _check(implementations[1], _inputs("decode", shape, dtype), scale)


@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_large_logits(implementations, stage, dtype):
    """A deterministic dominant key exposes unstable exp/softmax recurrences."""
    inputs = _inputs(stage, (1, 2, 129, 64), dtype)
    inputs[0].fill_(8)
    inputs[1].fill_(-8)
    if stage == "decode":
        inputs[3].fill_(-8)
        inputs[3][:, :, 127, :].fill_(8)
    else:
        inputs[1][:, :, 127, :].fill_(8)
    _check(implementations[stage == "decode"], inputs)


@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_zero_scale_is_uniform(implementations, stage):
    inputs = _inputs(stage, (2, 3, 129, 64), torch.float16)
    actual = implementations[stage == "decode"](*inputs, scale=0.0)
    values = inputs[2]
    if stage == "decode":
        values = torch.cat((inputs[4], values), dim=-2)
    expected = values.float().mean(dim=-2, keepdim=True).expand_as(actual)
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)
