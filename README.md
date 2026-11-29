# Triton Attention 作业

实现无 mask、无 dropout、非 causal 的 scaled dot-product attention，覆盖 prefill 和 decode。
默认路径均为本仓库编写的 Triton kernel；PyTorch SDPA 仅用于正确性和性能对照。
作业原文见 [homework.tex](homework_pdf/homework.tex) 与 [PDF](homework_pdf/大模型计算_HW2.pdf)。

| 阶段 | 自定义基线 | 优化实现 |
| --- | --- | --- |
| Prefill | QK、softmax、PV 三个 kernel，物化分数和概率矩阵 | 分块矩阵乘法与 online softmax 融合，FP32 累加 |
| Decode | 每个 batch/head 单个 program 顺序读取 KV | 直接读取分离的 KV，长序列分段并行，再稳定合并 |

接口接收连续 CUDA tensor，支持 FP16、BF16、FP32 和显式 `scale`。Prefill 输入为
`[B,H,L,D]`；decode 的 Q/K/V 为 `[B,H,1,D]`，历史 KV 为 `[B,H,T,D]`。
两者均返回与 Q 同形状、同 dtype 的结果，且不修改输入。边界由 mask 处理。

## 环境

本次验证环境为 Linux、RTX 4090、PyTorch `2.8.0+cu128`、Triton `3.4.0`、CUDA runtime `12.8`。
在匹配的 CUDA 环境中安装：

```bash
python -m pip install -r requirements-triton.txt
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.version.cuda, torch.cuda.is_available())"
```

课程原始 [requirements.txt](requirements.txt) 保留，其中 Torch `2.13.0`、NineToothed `0.26.0`
组合未在本次服务器上验证。Triton 路径不需要 NineToothed、Transformers 或编译 CUDA 扩展。
新的独立环境安装步骤见 [复现教程](TUTORIAL.md)。

## 运行与测试

从项目根目录执行：

```bash
python main.py --stage prefill --backends torch triton_baseline triton --lengths 128 1024
python main.py --stage decode --backends torch triton_baseline triton --lengths 0 128 4096
python -m pytest -q tests/test_attention.py
```

`--batch`、`--heads`、`--dim` 可改变输入形状。正确性不通过时程序会失败退出。
`main.py` 的 `torch` 对应 PyTorch SDPA，decode 计时包含 KV 拼接。
`triton_baseline` 与 `triton` 分别用于比较优化前后的自定义实现。
保留的 CUDA/NineToothed 目录属于原框架，本次实现与验收使用 Triton。

## 性能测量

```bash
python benchmarks/benchmark_attention.py --quick --output results/quick
python benchmarks/benchmark_attention.py --stage prefill --output results/prefill
python benchmarks/benchmark_attention.py --stage decode --output results/decode
```

脚本输出 CSV/JSON，记录预热后的延迟、TFLOPS、有效带宽、误差及环境信息。
编译不计入稳态时间；默认使用 CUDA event 计时，可通过 `--timer cudagraph` 另测图重放。
decode 同时区分含拼接的 `torch_sdpa` 和不含拼接的 `torch_sdpa_precat`。
有效带宽来自输入输出字节模型，实际 DRAM 利用率需查看 Nsight Compute 数据。

## 文件导航

| 文件 | 用途 |
| --- | --- |
| [ops/triton/torch.py](ops/triton/torch.py) | 输入校验、公开接口、输出分配 |
| [prefill kernel](ops/triton/kernels/scaled_dot_product_attention_prefill.py) | 融合 kernel 和 tile 配置 |
| [prefill baseline](ops/triton/kernels/prefill_baseline.py) | 三核自定义基线 |
| [decode kernel](ops/triton/kernels/scaled_dot_product_attention_decode.py) | 顺序基线、分段计算、稳定合并 |
| [tests](tests/test_attention.py) | dtype、边界、scale、稳定性与输入不变性检查 |
| [profiling 入口](benchmarks/profile_attention.py) | 排除预热与编译的 Nsight 采集区间 |
| [REPORT.md](REPORT.md) | 作业报告与实测结论 |
| [TUTORIAL.md](TUTORIAL.md) | 算法推导和手动复现 |
| [PROCESS.md](PROCESS.md) | 开发进度与交接记录 |

提交前请审阅 [HONOR-CODE.md](HONOR-CODE.md)，核实资料和工具使用说明，并由本人填写姓名、学号和签名。
按作业要求将提交文件夹命名为 `学号_Attention_姓名`。
