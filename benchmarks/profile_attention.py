"""Warm up one workload, then bracket launches for Nsight Systems/Compute.

Examples (run from the project root):
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o results/prefill_nsys python benchmarks/profile_attention.py --stage prefill
  ncu --profile-from-start off --set full -o results/decode_ncu \
      python benchmarks/profile_attention.py --stage decode --shape 1,1,4096,64

The default capture contains one complete attention call. A split decode call
can contain two kernels. Compilation and warmup occur outside the capture.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_attention import (
    BACKENDS, DTYPES, environment, make_callable, make_inputs, parse_shape, timing_scope,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--backend", choices=BACKENDS, default="triton")
    parser.add_argument("--shape", type=parse_shape, default=(4, 32, 1024, 64))
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--scale", type=float)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for profiling.")
    if args.warmup < 1 or args.iterations < 1:
        raise SystemExit("warmup and iterations must both be positive")
    torch.manual_seed(2026)
    print(json.dumps({"environment": environment(), "workload": vars(args),
                      "timing_scope": timing_scope(args.stage, args.backend)}, indent=2), flush=True)
    with torch.inference_mode():
        inputs = make_inputs(args.stage, args.shape, DTYPES[args.dtype])
        function = make_callable(args.stage, args.backend, inputs, args.scale)
        for _ in range(args.warmup):
            output = function()
        torch.cuda.synchronize()
        label = f"attention/{args.stage}/{args.backend}"
        torch.cuda.cudart().cudaProfilerStart()
        try:
            torch.cuda.nvtx.range_push(label)
            try:
                for _ in range(args.iterations):
                    output = function()
                torch.cuda.synchronize()
            finally:
                torch.cuda.nvtx.range_pop()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        assert torch.isfinite(output).all().item(), "non-finite profiled output"
    print(f"Profiled {args.iterations} attention call(s) inside CUDA profiler/NVTX range.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
