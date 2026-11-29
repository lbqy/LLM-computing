# 从公式到 GPU：Attention 手动复现教程

这份教程按“理解接口、运行基线、读懂优化、检查数据”的顺序组织。
最终实验结论见 [REPORT.md](REPORT.md)，作业约束以 [homework.tex](homework_pdf/homework.tex) 为准。

## 1. 准备环境

代码在 Linux CUDA 服务器上运行。Windows 本地可以编辑文件，再通过 SSH 连接：

```bash
ssh -p <端口> <用户名>@<服务器地址>
cd <项目目录>
```

本次隔离工作目录为 `/root/attention_triton_hw2`，已验证的解释器为
`/root/miniconda3/bin/python`。其环境是 RTX 4090、PyTorch `2.8.0+cu128`、Triton `3.4.0`、
CUDA runtime `12.8`。在该服务器复现时，可以先执行：

```bash
cd /root/attention_triton_hw2
export PATH=/root/miniconda3/bin:$PATH
nvidia-smi
python -c "import torch, triton; print('Torch:', torch.__version__); print('Triton:', triton.__version__); print('CUDA:', torch.version.cuda); print('Available:', torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```

在另一台 Linux CUDA 机器上，建议建立独立虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-triton.txt
```

这里的 PyTorch wheel 来自[官方历史版本安装页](https://pytorch.org/get-started/previous-versions/)。
GPU 驱动必须能够运行对应 CUDA runtime。`torch.cuda.is_available()` 应为 `True`。
原课程 `requirements.txt` 中的 Torch 2.13.0/NineToothed 0.26.0 组合保留供课程环境使用，
本次测试没有证明该组合的兼容性。

## 2. 先确定计算的含义

计算目标为

\[
O=\operatorname{softmax}(sQK^{\mathsf T})V,\qquad
s=\begin{cases}1/\sqrt D,&\text{未指定 scale},\\ \text{scale},&\text{显式指定。}\end{cases}
\]

softmax 沿 Key 的序列维归一化。作业不包含 causal mask、padding mask、dropout、RoPE、GQA/MQA。
特别注意：prefill 默认允许每个 Query 关注所有 Key，不能自行只计算下三角。

| 阶段 | Q | K、V | 历史 KV | 输出 |
| --- | --- | --- | --- | --- |
| Prefill | `[B,H,L,D]` | `[B,H,L,D]` | 无 | `[B,H,L,D]` |
| Decode | `[B,H,1,D]` | `[B,H,1,D]` | `[B,H,T,D]` | `[B,H,1,D]` |

decode 的逻辑序列是“历史 T 个 token + 新 token”，长度为 `T+1`。
缓存由调用方管理；本项目只读缓存，不分配、追加或修改用户传入的历史数据。
`T=0` 时唯一可关注的 Value 就是新 V，所以输出应等于新 V。

公开接口位于 [ops/triton/torch.py](ops/triton/torch.py)：

```python
from ops.triton.torch import (
    scaled_dot_product_attention_prefill,
    scaled_dot_product_attention_decode,
)

out = scaled_dot_product_attention_prefill(q, k, v)
out = scaled_dot_product_attention_decode(q, k, v, past_k, past_v, scale=0.2)
```

输入必须为连续的 CUDA tensor，dtype、设备、B/H/D 必须一致。`scale=0` 是合法值，
会使所有位置权重相同；不能用 `scale or default_scale` 处理默认参数。

## 3. 运行小规模正确性检查

先运行适合观察边界的非整齐尺寸，再运行完整测试：

```bash
python main.py --stage prefill --backends torch triton_baseline triton --batch 1 --heads 2 --dim 80 --lengths 33 129
python main.py --stage decode --backends torch triton_baseline triton --batch 1 --heads 2 --dim 80 --lengths 0 33 4097
python -m pytest -q tests/test_attention.py
```

`main.py` 会检查输出并打印预热后的微秒延迟；断言失败会终止运行。
本次 RTX 4090 上 80 项测试全部通过。完整测试对照 FP32 数学实现和 PyTorch SDPA，覆盖 FP16/BF16/FP32、tile 尾部、
非二次幂 D、正负及零 scale、空历史缓存、大 logits 和输入不变性。
具体容差写在测试文件中；不能把 FP16/BF16 累加顺序差异当作逐位相等问题。
修改 kernel 后先通过测试，再比较性能。

本次环境还发现一个参考后端问题：Torch 2.8 默认 SDPA 在部分 shape/dtype 的零或负
`scale` 下返回 NaN，而相同输入的 FP32 数学表达式和显式 MATH 后端正常。
因此测试对 `scale <= 0` 显式选择 `sdpa_kernel(SDPBackend.MATH)`，仍保留合法非正
scale 的全部检查，并未修改 Triton 结果去匹配 NaN。默认分派的异常另用脚本独立记录：

```bash
python benchmarks/check_sdpa_scale.py --output results/sdpa_scale.json
```

此次诊断中，默认后端的 18 组结果有 5 组非有限，MATH 后端的 18 组均有限。
这是当前环境和诊断输入的实测现象，不表示所有 Torch 版本或所有非正 scale 都有问题。
JSON 保存 dtype、shape、scale、NaN 数量和误差；诊断不会静默替换默认后端。

## 4. Prefill：从三个 kernel 到融合计算

先读 [prefill_baseline.py](ops/triton/kernels/prefill_baseline.py)。它依次计算：

1. `score_kernel`：分块 QK 矩阵乘法，写出 FP32 分数矩阵。
2. `softmax_kernel`：逐行减去最大值、求指数和、归一化，写出概率矩阵。
3. `value_kernel`：分块计算 PV，输出 Attention。

这条路径直观，但分数和概率都有 `B×H×L×L` 个元素。
FP16 输入时，两份中间存储分别使用 FP32 和 FP16，合计约 `6BHL²` 字节，
并且需要在 kernel 之间写回和读出。

融合版见 [scaled_dot_product_attention_prefill.py](ops/triton/kernels/scaled_dot_product_attention_prefill.py)。
每个 program 负责一组 Query 行，保留 Q tile，沿 Key 方向读取 K/V tile。
对一行 Query，维护最大值 `m`、指数和 `l` 和**未归一化**输出分子 `a`。
新 tile 的分数为 `z` 时，更新规则是：

\[
m'=\max(m,\max z),\qquad \alpha=e^{m-m'},\qquad p=e^{z-m'},
\]
\[
\ell'=\alpha\ell+\sum p,\qquad a'=\alpha a+pV.
\]

遍历完成后只计算一次 `a/l`。当最大值上升时，旧指数和与旧分子必须同时乘 `alpha`；
漏掉任何一个都会导致跨 tile 的结果错误。代码使用 `exp2(z * log2(e))` 实现相同递推。
QK、PV 采用 `tl.dot`，累加量和 softmax 状态为 FP32；概率在 PV 前转换到 V 的 dtype。
FP32 输入使用 `tf32x3`，见 [Triton dot API](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)。

边界处理需要分别理解三个 mask：

- Query 尾部：越界行不读取 Q，也不写出 O。
- Key 尾部：越界分数设置为负无穷，保证其 softmax 权重为零。
- D 尾部：把 D 补到适合 tile 的大小，越界元素加载为零，输出只写真实 D。

不能只把越界 Key 加载为零而保留零分数，否则 softmax 会给不存在的 token 分配概率。
宽度超过 256 的 head 使用自定义分块三核路径，避免融合 tile 超出共享内存容量。

离线实验后，默认配置对 `L >= 512` 的常见形状加大 Query tile：
`D <= 64` 使用 `(M,N,warps,stages)=(128,64,4,3)`，
`64 < D <= 128` 使用 `(128,64,8,3)`。短序列和更宽 head 保留较小 tile。
这些选择写在 `configuration()`，不会在用户调用时搜索参数。

## 5. Decode：切分 KV 并稳定合并

decode 只有一行 Q，运算主要是点积与向量加权求和。
如果每个 `(batch, head)` 只启动一个 program，较小 B/H 与较长 T 可能无法提供足够 GPU 并行度。
[decode kernel](ops/triton/kernels/scaled_dot_product_attention_decode.py) 保留这个顺序路径作为基线，
优化版将长 KV 序列切成多个 partition，交给不同 program 同时读取。

每个 partition 用 online softmax 得到 `(m_j, l_j, a_j)`。合并时先统一指数基准：

\[
M=\max_j m_j,\quad w_j=e^{m_j-M},\quad
O=\frac{\sum_j w_j a_j}{\sum_j w_j\ell_j}.
\]

不能直接对各 partition 的归一化输出取平均，因为它们的概率质量不同。
实现中的最大值以 `exp2` 的指数单位保存，所以合并也使用 `exp2`，公式含义不变。
中间状态只需 `O(BH×分段数×D)` 存储，无需保存完整分数向量。

KV 索引小于 T 时读取历史缓存，等于 T 时读取新 token，越过 partition 尾部的元素被 mask。
这一处理既避免 `torch.cat`，也确保新 token 只参与一次。
短序列使用单 partition，省去中间缓冲和第二个 kernel 的启动成本。
分段过多会增加合并和调度开销，因此“更多 program”不保证总是更快。

当前规则根据 `B×H` 估计目标并行度，目标 split 数不超过 128。
每段长度以历史长度 `T`（代码中的 `length - 1`）计算，再向二次幂取整，
避免新增的一个 token 恰好越过边界、把整段长度翻倍。最终仍按 `T+1` 计算实际分段数，
所以新 token 必要时可以单独落在最后一段。

## 6. 复现性能数据并读懂口径

先跑短测试，再生成完整 CSV/JSON：

```bash
python benchmarks/benchmark_attention.py --quick --output results/quick
python benchmarks/benchmark_attention.py --stage prefill --output results/prefill
python benchmarks/benchmark_attention.py --stage decode --output results/decode
python benchmarks/benchmark_attention.py --stage decode --shape 1,1,16384,64 --output results/decode_single_head
```

`--shape B,H,L_or_T,D` 可以重复传入；其他选项见 `--help`。
每项测量前先检查正确性、触发 JIT 编译并预热。CSV 便于作图，JSON 同时保存 GPU、
驱动、Torch/Triton 和计时参数，避免把不同环境的数据混在一起。

| 后端名 | 含义 |
| --- | --- |
| `torch_eager` | 原始数学表达式，独立 matmul/softmax；decode 含拼接 |
| `triton_baseline` | 自定义的未优化/顺序版本 |
| `triton` | 本次优化实现 |
| `torch_sdpa` | PyTorch SDPA；decode 的计时函数内含 KV 拼接 |
| `torch_sdpa_precat` | 仅 decode，提前拼好 KV，计时只含 SDPA |

报告加速比时先指定对照对象，计算 `基线延迟/优化延迟`。
`torch_sdpa_precat` 有助于比较纯 Attention 计算，但其接口已经预先处理了分离缓存。

性能模型只统计两个乘法，不计 softmax 运算：

\[
F_{\mathrm{prefill}}=4BHL^2D,\qquad
F_{\mathrm{decode}}=4BH(T+1)D.
\]

`TFLOPS = F / (延迟秒 × 10¹²)`。有效带宽按“每个语义输入读一次、输出写一次”估算。
它忽略了 tile 重复读取、中间矩阵、KV 拼接和缓存命中，因此不是实测 DRAM 带宽；
`effective_bandwidth_pct` 也不能当作 Nsight 的 DRAM 利用率。

默认 `--timer event` 使用 CUDA event，`--timer cudagraph` 可单独测量图重放：

```bash
python benchmarks/benchmark_attention.py --stage decode --timer cudagraph --output results/decode_graph
```

图重放减少 Python 启动间隙，并重复访问同一组数据，可能更容易命中缓存。
两种计时结果必须标明模式，不能挑选各自更好的一列拼成同一组比较。

## 7. 用 Nsight 找到优化依据

`benchmarks/profile_attention.py` 在编译和预热后调用 `cudaProfilerStart/Stop`，
并添加 `attention/<stage>/<backend>` NVTX 范围。默认采集一次完整 Attention 调用，
split decode 会包含 partial 和 merge 两个 kernel。

本次 Nsight Systems 已实际成功采集时间线，其可执行文件位于
`/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys`：

```bash
mkdir -p results
NSYS=/opt/nvidia/nsight-compute/2025.1.1/host/target-linux-x64/nsys
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o results/decode_nsys python benchmarks/profile_attention.py --stage decode --backend triton --shape 1,1,16384,64 --iterations 10
"$NSYS" stats results/decode_nsys.nsys-rep
```

将 `--stage`、`--backend` 和 `--shape` 改为对应实验，可以比较基线/优化版本的 kernel
数量、主核与合并核耗时及 CUDA 调用间隙。时间线能解释启动与分段开销，但不提供
本作业所需的全部 DRAM/SM 性能计数器。采集区间参数见
[Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)。

Nsight Compute 路径为 `/opt/nvidia/nsight-compute/2025.1.1/ncu`。
本次已实际尝试采集，但返回 `ERR_NVGPUCTRPERM`；宿主机
`RmProfilingAdminOnly=1` 限制硬件计数器访问，因此没有获取到 DRAM/SM 利用率。
这个权限需要宿主机管理员处理，不能通过容器内安装工具或修改 Python 代码修复。
下面保留复现命令；在当前受限环境中预期复现权限错误，获得权限后才会生成可分析报告：

```bash
mkdir -p results
NCU=/opt/nvidia/nsight-compute/2025.1.1/ncu
"$NCU" --profile-from-start off --set full -o results/prefill_ncu python benchmarks/profile_attention.py --stage prefill --backend triton --shape 4,32,1024,64
"$NCU" --profile-from-start off --set full -o results/decode_ncu python benchmarks/profile_attention.py --stage decode --backend triton --shape 1,1,16384,64
"$NCU" --import results/prefill_ncu.ncu-rep --page details
```

获得有效报告后，优先关注 kernel 时间、SM/DRAM throughput、寄存器、共享内存和 occupancy。
Prefill 重点检查融合后是否减少 DRAM 流量，以及更大的 tile 是否导致资源压力；
decode 重点检查单 head 的并行度是否不足，以及 split 后的主核节省是否覆盖合并成本。
`--set full` 可能多次重放 kernel，profiling 的运行总时长不能作为普通 benchmark 延迟。
参数说明见 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)。

本次分析采用已获得的 Nsight Systems 时间线及明确标注的流量模型，
保留 NCU 权限错误记录，不将有效带宽换算值冒充硬件计数器测量。

## 8. 自己做一轮优化实验

建议每轮只改变一个因素，记录形状、正确性结果和相同计时模式下的延迟。

仓库提供可直接复现的有界配置实验：

```bash
python benchmarks/tune_attention.py --stage all --output results/tuning
python benchmarks/tune_attention.py --stage prefill --shape 4,32,1024,64 --output results/tuning_prefill_custom
python benchmarks/tune_attention.py --stage decode --shape 1,1,16384,64 --output results/tuning_decode_custom
```

默认实验共尝试 66 组配置，64 组正确性检查和计时通过；另外 2 组超过共享内存限制。
成功结果写入 `tuning.csv`，失败原因单独写入 `tuning_failures.csv`，JSON 同时保留两者。
失败配置不参与性能排名，也不会成为默认配置。这是手动执行的离线实验，
默认 Attention 调用不执行这些搜索。

实验先验证每个配置，再通过 CUDA graph 测量。输出预先分配，decode 中间缓冲的 GPU
读写和合并 kernel 包含在图重放中，Python 分配与启动开销不包含；
因此这份数据适合比较 tile/partition，不应与普通 event 计时列直接混用。

1. Prefill：读取 `configuration()`，比较 `BLOCK_M/BLOCK_N`、warp 数和 pipeline stages。
   内部 `launch(..., config=(M,N,warps,stages))` 支持显式实验配置；较大的 tile 可能提高复用，
   也可能提高寄存器和共享内存占用。
2. Decode：内部 `launch(..., split_size=..., block_n=...)` 支持控制每段长度与 KV tile。
   同时测 `B×H=1` 与较大 B/H，观察并行度需求的差异。
3. 保留没有收益的尝试。本次可用 Nsight Systems 的启动次数、kernel 时间和资源超限记录解释变化；
   若以后取得 NCU 权限，再补充硬件指标，然后决定是否修改默认配置。
   本实现没有运行时大规模 autotune，避免编译搜索影响作业的单测例时间限制。

修改后重新运行完整正确性测试和相关 benchmark，再将结论写入 `PROCESS.md` 与 `REPORT.md`。
提交前由本人阅读并补全 `HONOR-CODE.md` 的姓名、学号、签名及事实声明，
并按 `学号_Attention_姓名` 命名提交目录。
