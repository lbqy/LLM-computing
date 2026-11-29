"""Steady-state attention timings with transparent arithmetic/traffic models.

Examples:
    python benchmarks/benchmark_attention.py --quick
    python benchmarks/benchmark_attention.py --stage decode --shape 1,1,16384,64
    python benchmarks/benchmark_attention.py --stage prefill --timer cudagraph

``torch_sdpa`` includes the decode KV concatenations in the timed callable;
``torch_sdpa_precat`` excludes them. Effective GB/s counts each semantic input
once and the output once. It is a lower-bound traffic model, NOT measured DRAM
bandwidth. Use Nsight Compute for actual memory-throughput measurements.
"""

import argparse
import csv
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import triton
import triton.testing


DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
BACKENDS = ["torch_eager", "triton_baseline", "triton", "torch_sdpa", "torch_sdpa_precat"]


def parse_shape(text):
    try:
        shape = tuple(int(part) for part in text.replace("x", ",").split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("shape must be B,H,L_or_T,D") from exc
    if len(shape) != 4 or min(shape[0], shape[1], shape[3]) <= 0 or shape[2] < 0:
        raise argparse.ArgumentTypeError("shape must be B,H,L_or_T,D with positive B,H,D")
    return shape


def make_inputs(stage, shape, dtype, device="cuda"):
    batch, heads, length, dim = shape
    if stage == "prefill" and length == 0:
        raise ValueError("prefill length must be positive")
    qlength = length if stage == "prefill" else 1
    inputs = tuple(
        torch.randn(batch, heads, qlength, dim, dtype=dtype, device=device)
        for _ in range(3)
    )
    if stage == "decode":
        inputs += tuple(
            torch.randn(batch, heads, length, dim, dtype=dtype, device=device)
            for _ in range(2)
        )
    return inputs


def make_callable(stage, backend, inputs, scale=None):
    q, k, v = inputs[:3]
    if backend == "torch_eager":
        module = importlib.import_module("ops.base.impl")
        fn = getattr(module, "scaled_dot_product_attention_" + stage)
        return lambda: fn(*inputs, scale=scale)
    if backend in ("triton", "triton_baseline"):
        module = importlib.import_module("ops.triton.torch")
        suffix = "_baseline" if backend == "triton_baseline" else ""
        fn = getattr(module, "scaled_dot_product_attention_" + stage + suffix)
        return lambda: fn(*inputs, scale=scale)
    if backend == "torch_sdpa_precat":
        if stage != "decode":
            raise ValueError("torch_sdpa_precat only applies to decode")
        k_all = torch.cat((inputs[3], k), dim=-2)
        v_all = torch.cat((inputs[4], v), dim=-2)
        return lambda: F.scaled_dot_product_attention(q, k_all, v_all, scale=scale)
    if backend == "torch_sdpa":
        if stage == "prefill":
            return lambda: F.scaled_dot_product_attention(q, k, v, scale=scale)
        return lambda: F.scaled_dot_product_attention(
            q, torch.cat((inputs[3], k), dim=-2),
            torch.cat((inputs[4], v), dim=-2), scale=scale,
        )
    raise ValueError(f"Unknown backend: {backend}")


def environment():
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda, "nvidia_driver": driver,
        "gpu": properties.name, "compute_capability": [properties.major, properties.minor],
        "gpu_memory_bytes": properties.total_memory,
        "multiprocessor_count": properties.multi_processor_count,
    }


def default_shapes(stage, quick=False):
    if quick:
        return [(2, 4, 128, 64), (1, 2, 1024, 64)]
    if stage == "prefill":
        return [(4, 32, length, 64) for length in (128, 512, 1024, 2048)]
    return ([(4, 32, length, 64) for length in (128, 1024, 4096, 16384)]
            + [(1, 1, 1024, 64), (1, 1, 16384, 64)])


def timing_scope(stage, backend):
    if stage == "decode":
        if backend in ("torch_eager", "torch_sdpa"):
            return "decode including KV concatenation"
        if backend == "torch_sdpa_precat":
            return "decode with pre-concatenated KV; concatenation excluded"
        return "decode reading separate old/new KV directly"
    return "prefill complete attention call"


def measure(function, timer, warmup_ms, rep_ms):
    # Force all JIT compilation/autotuning and allocator initialization before
    # the benchmark implementation starts its warmup and timed repetitions.
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    if timer == "cudagraph":
        values = triton.testing.do_bench_cudagraph(
            function, rep=rep_ms, quantiles=[0.5, 0.2, 0.8],
        )
    else:
        values = triton.testing.do_bench(
            function, warmup=warmup_ms, rep=rep_ms, quantiles=[0.5, 0.2, 0.8],
        )
    return tuple(float(value) for value in values)


def write_results(prefix, metadata, rows):
    prefix = Path(prefix)
    if prefix.suffix in (".csv", ".json"):
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "results": rows}, handle, indent=2, ensure_ascii=False)
    if rows:
        with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prefill", "decode", "all"], default="all")
    parser.add_argument("--backends", nargs="+", choices=BACKENDS)
    parser.add_argument("--shape", action="append", type=parse_shape, help="repeatable B,H,L_or_T,D")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--seq-lens", nargs="+", type=int)
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--scale", type=float)
    parser.add_argument("--timer", choices=["event", "cudagraph"], default="event")
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=100)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--peak-bandwidth-gbs", type=float,
                        help="optional hardware peak for the effective-bandwidth ratio")
    parser.add_argument("--output", default="results/benchmark", help="CSV/JSON output prefix")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for attention benchmarks.")
    if args.rep_ms <= 0 or args.warmup_ms < 0:
        raise SystemExit("rep-ms must be positive and warmup-ms nonnegative")
    if args.peak_bandwidth_gbs is not None and args.peak_bandwidth_gbs <= 0:
        raise SystemExit("peak-bandwidth-gbs must be positive")
    torch.manual_seed(2026)
    metadata = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(), "arguments": vars(args),
        "timing": "steady-state GPU milliseconds; compilation/autotuning excluded",
        "timer_note": ("CUDA graph replay; reduced Python launch gaps, repeated hot data"
                       if args.timer == "cudagraph" else
                       "triton.testing.do_bench CUDA events; standard cache flush between samples"),
        "flops_model": "4*B*H*Lq*Lkv*D; only QK and PV, excludes softmax",
        "traffic_model": "one read of each semantic input plus one output write; excludes intermediates, reloads and concatenation",
        "bandwidth_note": "effective GB/s and its peak ratio are model-based, not measured DRAM throughput/utilization",
    }
    rows = []
    stages = ["prefill", "decode"] if args.stage == "all" else [args.stage]
    with torch.inference_mode():
        for stage in stages:
            if args.shape:
                shapes = args.shape
            elif args.seq_lens:
                shapes = [(args.batch_size, args.num_heads, length, args.head_dim)
                          for length in args.seq_lens]
            else:
                shapes = default_shapes(stage, args.quick)
            backends = args.backends or ["torch_eager", "triton_baseline", "triton", "torch_sdpa"]
            if stage == "decode" and args.backends is None:
                backends = backends + ["torch_sdpa_precat"]
            for shape in shapes:
                inputs = make_inputs(stage, shape, DTYPES[args.dtype])
                if args.scale is not None and args.scale <= 0:
                    # Some Torch 2.8 fused SDPA paths return NaN for nonpositive
                    # scale. Keep custom-backend benchmarks usable with a
                    # mathematical SDPA oracle; the timed backend stays intact.
                    from torch.nn.attention import sdpa_kernel, SDPBackend
                    with sdpa_kernel(SDPBackend.MATH):
                        reference = make_callable(stage, "torch_sdpa", inputs, args.scale)()
                else:
                    reference = make_callable(stage, "torch_sdpa", inputs, args.scale)()
                for backend in backends:
                    if backend == "torch_sdpa_precat" and stage == "prefill":
                        continue
                    function = make_callable(stage, backend, inputs, args.scale)
                    actual = function()
                    atol, rtol = ((4e-2, 6e-2) if args.dtype == "bfloat16" else (8e-3, 2e-2))
                    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
                    max_error = (actual.float() - reference.float()).abs().max().item()
                    median, p20, p80 = measure(function, args.timer, args.warmup_ms, args.rep_ms)
                    batch, heads, length, dim = shape
                    lq, lkv = (length, length) if stage == "prefill" else (1, length + 1)
                    flops = 4 * batch * heads * lq * lkv * dim
                    io_bytes = (sum(x.numel() for x in inputs) + inputs[0].numel()) * inputs[0].element_size()
                    effective_gbs = io_bytes / (median * 1e6)
                    row = {
                        "stage": stage, "backend": backend, "batch": batch, "heads": heads,
                        "length": length, "head_dim": dim, "dtype": args.dtype,
                        "scale": args.scale, "timer": args.timer, "median_ms": median,
                        "p20_ms": p20, "p80_ms": p80, "tflops": flops / (median * 1e9),
                        "model_flops": flops, "model_io_bytes": io_bytes,
                        "effective_gbs": effective_gbs,
                        "effective_bandwidth_pct": (100 * effective_gbs / args.peak_bandwidth_gbs
                                                    if args.peak_bandwidth_gbs else None),
                        "max_abs_error_vs_sdpa": max_error,
                        "timing_scope": timing_scope(stage, backend),
                    }
                    rows.append(row)
                    write_results(args.output, metadata, rows)
                    print(f"{stage:7} {str(shape):22} {backend:19} {median * 1e3:9.3f} us  "
                          f"{row['tflops']:8.3f} TFLOPS  {effective_gbs:9.2f} effective GB/s", flush=True)
    print(f"Saved {len(rows)} measurements to {args.output}.csv and .json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
