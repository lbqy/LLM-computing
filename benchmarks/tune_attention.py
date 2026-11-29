"""Bounded attention launch experiments, validated before CUDA graph timing.

Run ``python benchmarks/tune_attention.py --stage all`` on an otherwise idle GPU.
The output tensor is allocated once per shape. Decode's partial buffers remain
inside its launch callable; graph replay times their GPU accesses and both
kernels, but does not measure Python allocator overhead. Compilation, reference
attention and correctness comparisons are excluded from the measured interval.

Valid timings go to results/tuning.{json,csv}; failed configurations are recorded
separately in the JSON ``failures`` array and results/tuning_failures.csv.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import triton.testing

from benchmarks.benchmark_attention import DTYPES, environment, make_inputs, parse_shape
from ops.triton.kernels.scaled_dot_product_attention_prefill import (
    launch as prefill_launch,
)
from ops.triton.kernels.scaled_dot_product_attention_decode import (
    configuration as decode_configuration,
    launch as decode_launch,
)


PREFILL_SHAPES = [(4, 32, 512, 64), (4, 32, 2048, 64), (2, 8, 1024, 128)]
DECODE_SHAPES = [
    (1, 1, 1024, 64), (1, 1, 16384, 64), (4, 32, 1024, 64),
    (4, 32, 16384, 64), (2, 8, 8192, 128),
]
PREFILL_CONFIGS = [
    (32, 64, 4, 3), (64, 64, 4, 3), (64, 64, 4, 2),
    (64, 128, 4, 3), (128, 64, 4, 3), (128, 64, 8, 3), (128, 128, 8, 3),
]
COMMON_FIELDS = ["stage", "batch", "heads", "length", "head_dim", "dtype", "config", "parameters"]
RESULT_FIELDS = COMMON_FIELDS + ["median_ms", "p20_ms", "p80_ms", "max_abs_error_vs_sdpa"]
FAILURE_FIELDS = COMMON_FIELDS + ["phase", "exception_type", "reason"]


def candidates(stage, shape):
    if stage == "prefill":
        return [
            (f"m{m}_n{n}_w{warps}_s{stages}", {"config": (m, n, warps, stages)})
            for m, n, warps, stages in PREFILL_CONFIGS
        ]
    return [
        ("baseline", {"baseline": True}),
        ("default", {}),
        ("single_n128", {"split_size": shape[2] + 1, "block_n": 128}),
    ] + [
        (f"split{partition}_n{block_n}", {"split_size": partition, "block_n": block_n})
        for partition in (256, 512, 1024) for block_n in (64, 128)
    ]


def write_results(prefix, metadata, results, failures):
    prefix = Path(prefix)
    if prefix.suffix in (".json", ".csv"):
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"metadata": metadata, "results": results, "failures": failures},
            handle, ensure_ascii=False, indent=2,
        )
    # Keep invalid timings out of the successful-measurement CSV entirely.
    for path, rows, fields in (
        (prefix.with_suffix(".csv"), results, RESULT_FIELDS),
        (prefix.parent / (prefix.name + "_failures.csv"), failures, FAILURE_FIELDS),
    ):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                serialized = dict(row)
                serialized["parameters"] = json.dumps(row["parameters"], sort_keys=True)
                writer.writerow(serialized)


def reference_output(stage, inputs, scale):
    q, k, v = inputs[:3]
    if stage == "decode":
        k = torch.cat((inputs[3], k), dim=-2)
        v = torch.cat((inputs[4], v), dim=-2)
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prefill", "decode", "all"), default="all")
    parser.add_argument("--shape", action="append", type=parse_shape,
                        help="optional repeatable B,H,L_or_T,D override")
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--rep-ms", type=int, default=60)
    parser.add_argument("--output", default="results/tuning", help="JSON/CSV output prefix")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.rep_ms <= 0:
        raise SystemExit("rep-ms must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for attention tuning.")
    torch.manual_seed(2026)
    metadata = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment(),
        "arguments": vars(args),
        "timer": "triton.testing.do_bench_cudagraph; warmed CUDA graph replay",
        "timing_scope": (
            "Preallocated output; decode partial-buffer allocation remains inside the callable. "
            "GPU partial accesses and merge kernels are included; Python allocation and launch "
            "overhead, compilation and correctness checks are excluded from graph replay."
        ),
        "correctness": "Compared with PyTorch SDPA before every configuration is timed",
        "failure_policy": "Invalid configurations are omitted from results and logged in failures",
    }
    stages = ("prefill", "decode") if args.stage == "all" else (args.stage,)
    results, failures = [], []
    write_results(args.output, metadata, results, failures)
    with torch.inference_mode():
        for stage in stages:
            shapes = args.shape or (PREFILL_SHAPES if stage == "prefill" else DECODE_SHAPES)
            for shape in shapes:
                inputs = make_inputs(stage, shape, DTYPES[args.dtype])
                output = torch.empty_like(inputs[0])
                scale = 1.0 / math.sqrt(shape[-1])
                reference = reference_output(stage, inputs, scale)
                for label, kwargs in candidates(stage, shape):
                    parameters = dict(kwargs)
                    if stage == "decode":
                        partition, splits, block_n = decode_configuration(
                            shape[0] * shape[1], shape[2] + 1, shape[3], **kwargs,
                        )
                        parameters["resolved"] = {
                            "partition": partition, "splits": splits, "block_n": block_n,
                        }
                    common = {
                        "stage": stage, "batch": shape[0], "heads": shape[1],
                        "length": shape[2], "head_dim": shape[3], "dtype": args.dtype,
                        "config": label, "parameters": parameters,
                    }
                    launch = prefill_launch if stage == "prefill" else decode_launch
                    function = lambda: launch(*inputs, output, scale, **kwargs)
                    phase = "compile_and_launch"
                    try:
                        function()
                        torch.cuda.synchronize()
                        phase = "correctness"
                        atol, rtol = ((4e-2, 6e-2) if args.dtype == "bfloat16" else (8e-3, 2e-2))
                        torch.testing.assert_close(output, reference, atol=atol, rtol=rtol)
                        max_error = (output.float() - reference.float()).abs().max().item()
                        phase = "warmup"
                        for _ in range(5):
                            function()
                        torch.cuda.synchronize()
                        phase = "timing"
                        median, p20, p80 = triton.testing.do_bench_cudagraph(
                            function, rep=args.rep_ms, quantiles=[0.5, 0.2, 0.8],
                        )
                        measurements = (float(median), float(p20), float(p80))
                        if not all(math.isfinite(value) and value > 0 for value in measurements):
                            raise ValueError(f"Invalid latency measurement: {measurements}")
                        results.append({
                            **common, "median_ms": measurements[0], "p20_ms": measurements[1],
                            "p80_ms": measurements[2], "max_abs_error_vs_sdpa": max_error,
                        })
                        print(f"PASS {stage:7} {str(shape):23} {label:23} {median * 1e3:9.3f} us", flush=True)
                    except Exception as exc:
                        failures.append({
                            **common, "phase": phase, "exception_type": type(exc).__name__,
                            "reason": str(exc),
                        })
                        print(f"FAIL {stage:7} {str(shape):23} {label:23} {phase}: {exc}", flush=True)
                    write_results(args.output, metadata, results, failures)
    print(f"Saved {len(results)} valid measurements and {len(failures)} failures to {args.output}.*", flush=True)
    # Some invalid launch configurations are expected during tuning; callers can
    # inspect failures while keeping the successful measurements from this run.
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
