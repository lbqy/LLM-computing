"""Explicit FlashAttention-2 comparison, using one CUDA graph timing protocol."""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
import triton
import triton.testing
from benchmarks.benchmark_attention import make_inputs, environment
from ops.triton.kernels.scaled_dot_product_attention_prefill import launch as prefill
from ops.triton.kernels.scaled_dot_product_attention_decode import launch as decode


def main():
    torch.manual_seed(2026)
    rows, backend_evidence = [], []
    shapes = {
        'prefill': [(4,32,n,64) for n in (128,512,1024,2048)] + [(2,8,1024,128)],
        'decode': [(1,1,1024,64),(1,1,16384,64),(4,32,1024,64),(4,32,16384,64)],
    }
    with torch.inference_mode(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for stage, cases in shapes.items():
            for shape in cases:
                inputs = make_inputs(stage, shape, torch.float16)
                q,k,v=inputs[:3]
                out=torch.empty_like(q)
                scale=1/math.sqrt(shape[-1])
                if stage=='prefill':
                    ref_args=(q,k,v)
                    initial=(64,64,4,3) if shape[-1]<=64 else (32,64,4,3)
                    funcs={
                        'baseline':lambda:prefill(q,k,v,out,scale,baseline=True),
                        'fused_initial':lambda:prefill(q,k,v,out,scale,config=initial),
                        'optimized':lambda:prefill(q,k,v,out,scale),
                        'flash_v2':lambda:F.scaled_dot_product_attention(q,k,v),
                    }
                else:
                    pk,pv=inputs[3:]
                    ka,va=torch.cat((pk,k),-2),torch.cat((pv,v),-2)
                    ref_args=(q,ka,va)
                    old_target=max(1,min(32,triton.cdiv(512,shape[0]*shape[1])))
                    old_part=max(256,triton.next_power_of_2(triton.cdiv(shape[2]+1,old_target)))
                    funcs={
                        'baseline':lambda:decode(q,k,v,pk,pv,out,scale,baseline=True),
                        'split_initial':lambda:decode(q,k,v,pk,pv,out,scale,split_size=old_part,block_n=128),
                        'optimized':lambda:decode(q,k,v,pk,pv,out,scale),
                        'flash_v2_precat':lambda:F.scaled_dot_product_attention(q,ka,va),
                        'flash_v2_concat':lambda:F.scaled_dot_product_attention(q,torch.cat((pk,k),-2),torch.cat((pv,v),-2)),
                    }
                ref=F.scaled_dot_product_attention(*ref_args)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    F.scaled_dot_product_attention(*ref_args)
                names=[e.key for e in prof.key_averages() if 'attention' in e.key]
                assert 'aten::_scaled_dot_product_flash_attention' in names, names
                backend_evidence.append({'stage':stage,'shape':shape,'operators':names})
                for backend,fn in funcs.items():
                    torch.testing.assert_close(fn(),ref,atol=8e-3,rtol=2e-2)
                    for _ in range(5):fn()
                    torch.cuda.synchronize()
                    median,p20,p80=triton.testing.do_bench_cudagraph(fn,rep=100,quantiles=[.5,.2,.8])
                    b,h,n,d=shape
                    lq,lkv=(n,n) if stage=='prefill' else (1,n+1)
                    flops=4*b*h*lq*lkv*d
                    nbytes=(sum(x.numel() for x in inputs)+q.numel())*2
                    row=dict(stage=stage,shape=shape,backend=backend,median_us=median*1000,
                             p20_us=p20*1000,p80_us=p80*1000,tflops=flops/(median*1e9),
                             effective_gbs=nbytes/(median*1e6))
                    rows.append(row)
                    print(f'{stage} {shape} {backend:20} {median*1000:.3f} us',flush=True)
    payload=dict(environment=environment(),timer='CUDA graph replay',results=rows,
                 reference='PyTorch 2.8 SDPA, explicitly forced FLASH_ATTENTION (FlashAttention-2)',
                 backend_evidence=backend_evidence)
    target=ROOT/'results'/'fa_reference.json'
    target.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(target,flush=True)


if __name__=='__main__':main()
