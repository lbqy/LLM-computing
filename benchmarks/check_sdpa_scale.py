"""Diagnose CUDA SDPA behavior for zero, negative, and positive scale.

This probe records default dispatch and explicit MATH-backend results against
an FP32 mathematical reference. Non-finite results and exceptions are retained
in the JSON; this diagnostic never silently substitutes another backend.

Run: python benchmarks/check_sdpa_scale.py --output results/sdpa_scale.json
"""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def make_inputs(stage, length, dim, dtype):
    qlength = length if stage == "prefill" else 1
    klength = length if stage == "prefill" else length + 1
    q = torch.randn(1, 2, qlength, dim, dtype=dtype, device="cuda")
    k = torch.randn(1, 2, klength, dim, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    return q, k, v


def evaluate(q, k, v, scale, backend, reference):
    record = {"backend": backend}
    context = sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext()
    try:
        with context:
            actual = F.scaled_dot_product_attention(q, k, v, scale=scale)
        torch.cuda.synchronize()
        finite = torch.isfinite(actual)
        all_finite = finite.all().item()
        record.update({
            "all_finite": all_finite,
            "nan_count": torch.isnan(actual).sum().item(),
            "inf_count": torch.isinf(actual).sum().item(),
            "element_count": actual.numel(),
            "finite_fraction": finite.float().mean().item(),
            "max_abs_error_vs_fp32": ((actual.float() - reference).abs().max().item()
                                      if all_finite else None),
            "mean_abs_error_vs_fp32": ((actual.float() - reference).abs().mean().item()
                                       if all_finite else None),
            "error": None,
        })
    except Exception as exc:
        # A failed backend is diagnostic evidence, not grounds to change the
        # call under test. Preserve its exception and continue the comparison.
        record.update({"all_finite": False, "nan_count": None, "inf_count": None,
                       "element_count": q.numel(), "finite_fraction": None,
                       "max_abs_error_vs_fp32": None, "mean_abs_error_vs_fp32": None,
                       "error": f"{type(exc).__name__}: {exc}"})
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prefill", "decode", "all"], default="all")
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=list(DTYPES))
    parser.add_argument("--scales", nargs="+", type=float, default=[0.0, -0.3, 0.125])
    parser.add_argument("--length", type=int, default=128, help="prefill L or decode history T")
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--output", default="results/sdpa_scale.json")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this diagnostic.")
    if args.length <= 0 or args.head_dim <= 0 or not all(math.isfinite(s) for s in args.scales):
        raise SystemExit("length/head-dim must be positive and scales finite")
    torch.manual_seed(2026)
    stages = ["prefill", "decode"] if args.stage == "all" else [args.stage]
    rows = []
    with torch.inference_mode():
        for stage in stages:
            for dtype_name in args.dtypes:
                q, k, v = make_inputs(stage, args.length, args.head_dim, DTYPES[dtype_name])
                for scale in args.scales:
                    reference = ((q.float() @ k.float().transpose(-2, -1)) * scale).softmax(dim=-1) @ v.float()
                    for backend in ("default", "math"):
                        row = {"stage": stage, "dtype": dtype_name, "scale": scale,
                               "q_shape": list(q.shape), "kv_shape": list(k.shape),
                               "fp32_reference_all_finite": torch.isfinite(reference).all().item()}
                        row.update(evaluate(q, k, v, scale, backend, reference))
                        rows.append(row)
                        print(f"{stage:7} {dtype_name:8} scale={scale:7g} {backend:7} "
                              f"finite={row['all_finite']} NaN={row['nan_count']} "
                              f"max_error={row['max_abs_error_vs_fp32']} "
                              f"exception={row['error']}", flush=True)
    summary = {
        backend: {"cases": sum(row["backend"] == backend for row in rows),
                  "nonfinite_or_error": sum(row["backend"] == backend and not row["all_finite"]
                                            for row in rows)}
        for backend in ("default", "math")
    }
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "arguments": vars(args),
        "enabled_default_backends": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "memory_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
        "reference": "softmax((float32(Q) @ float32(K).T) * scale) @ float32(V)",
        "note": "Default dispatch is measured as-is; its concrete selected kernel is not inferred. Null error metrics mean non-finite output or an exception, not zero error.",
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"metadata": metadata, "summary": summary, "results": rows},
                                      indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved diagnostic: {destination}; summary={summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
