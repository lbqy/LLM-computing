"""Entry point for correctness and warmed-up attention benchmarks."""
import argparse
import importlib
import math
import torch
import torch.nn.functional as F
import triton.testing


def generate_prefill_input(batch_size, num_heads, seq_len, head_dim, dtype, device):
    shape = (batch_size, num_heads, seq_len, head_dim)
    values = tuple(torch.randn(shape, dtype=dtype, device=device) for _ in range(3))
    return values, torch.empty_like(values[0])


def generate_decode_input(batch_size, num_heads, seq_len, head_dim, dtype, device):
    shape = (batch_size, num_heads, 1, head_dim)
    past_shape = (batch_size, num_heads, seq_len, head_dim)
    values = tuple(torch.randn(shape, dtype=dtype, device=device) for _ in range(3))
    values += tuple(torch.randn(past_shape, dtype=dtype, device=device) for _ in range(2))
    return values, torch.empty_like(values[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prefill', 'decode'], default='prefill')
    parser.add_argument('--backends', nargs='+', default=['torch'],
                        choices=['torch', 'triton', 'triton_baseline', 'ninetoothed', 'cuda'])
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--heads', type=int, default=32)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--lengths', type=int, nargs='+', default=[2**i for i in range(11)])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    torch.manual_seed(0)
    generator = generate_prefill_input if args.stage == 'prefill' else generate_decode_input
    for length in args.lengths:
        inputs, out = generator(args.batch, args.heads, length, args.dim, torch.float16, 'cuda')
        q, k, v = inputs[:3]
        if args.stage == 'decode':
            k, v = torch.cat((inputs[3], k), -2), torch.cat((inputs[4], v), -2)
        reference = (torch.softmax(q.float() @ k.float().transpose(-2, -1) /
                                  math.sqrt(args.dim), -1) @ v.float()).to(q.dtype)
        for backend in args.backends:
            if backend == 'torch':
                if args.stage == 'decode':
                    def run():
                        return F.scaled_dot_product_attention(
                            inputs[0], torch.cat((inputs[3], inputs[1]), -2),
                            torch.cat((inputs[4], inputs[2]), -2))
                else:
                    def run():
                        return F.scaled_dot_product_attention(*inputs)
            elif backend == 'cuda':
                module = importlib.import_module('cuda_attention')
                function = getattr(module, 'scaled_dot_product_attention_' + args.stage)
                def run():
                    function(*inputs, output=out)
                    return out
            else:
                module = importlib.import_module('ops.' + backend.split('_')[0] + '.torch')
                name = 'scaled_dot_product_attention_' + args.stage
                function = getattr(module, name + ('_baseline' if backend.endswith('_baseline') else ''))
                def run():
                    return function(*inputs)
            actual = run()
            torch.testing.assert_close(actual, reference, atol=0.01, rtol=0.01)
            ms = triton.testing.do_bench(run, warmup=100, rep=200)
            print(f'{args.stage} L/T={length:5d} {backend:16s} PASS {ms * 1000:.3f} us')


if __name__ == '__main__':
    main()
