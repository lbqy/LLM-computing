# Attention 算子实验报告

我使用 Triton 完成了 prefill 与 decode 的基线和优化实现，默认接口保持无 mask、无 dropout、非 causal。两阶段均直接计算 Attention，没有调用现成 Attention 库作为提交算子；PyTorch SDPA 仅用于交叉验证和性能比较。AI 辅助和参考资料的实际使用情况见 [HONOR-CODE.md](HONOR-CODE.md)。

## 实现与优化依据

Prefill 的[基线](ops/triton/kernels/prefill_baseline.py)依次执行 QKᵀ、逐行 softmax 和 PV，将分数与概率写入显存。[优化 kernel](ops/triton/kernels/scaled_dot_product_attention_prefill.py)按 Query 行分块，循环读取 KV tile，用 Tensor Core 完成两次矩阵乘，并在片上维护行最大值 m、指数和 ℓ、未归一化输出 u。新 tile 到来时，旧状态乘以 exp(m旧−m新)，再累加新 tile 的贡献，最后输出 u/ℓ。这样省去了两个 BH×L×L 中间张量，长序列的收益尤其明显。所有累加使用 FP32，长度和维度尾部通过 mask 处理；较宽的 D>256 回退到分块基线。

[Decode](ops/triton/kernels/scaled_dot_product_attention_decode.py)直接读取分离的历史 KV 与新 token，不执行 `torch.cat`。基线由一个 program 处理一个 head；优化版沿 cache 长度切分，在 `_partial_attention` 中输出各段的 m、ℓ、u，再由 `_merge_partials` 以 exp(m段−m全局) 加权合并。短 cache 保留单 kernel，避免不必要的归并开销。该优化主要解决少量 head 时并行度不足的问题。

[调参实验](results/tuning.json)共有 64 项通过校验并取得有效计时，另 2 项因共享内存需求 163840 字节超过硬件限制 101376 字节而失败，未混入有效结果。Prefill 在 D=64、L≥512 时采用 M=128、N=64、4 warps；D=128 时采用 8 warps。增大 tile 并不总会更快：它减少重复读取，也增加资源占用。Decode 的单 head 长 cache 在分段大小 256 时明显优于 1024；最终策略依据历史长度选择分段，避免 T+1 恰好跨越二次幂边界时无意扩大分段。默认运行采用固定启发式，没有逐测例自动调优搜索。

## 正确性与环境

[80 项测试全部通过](results/tests.log)，覆盖 FP16/BF16/FP32、非整齐长度和 D、空 cache、零/负 scale、大 logits，并检查形状、数据类型和输入未被修改。输出同时对照 FP32 数学实现与 SDPA；当前 Torch 的默认 CUDA SDPA 在部分非正 scale 下出现 NaN，因此这些用例使用其 MATH 后端交叉验证，异常复现见 [sdpa_scale.json](results/sdpa_scale.json)。测试的 atol/rtol 分别为 FP16：0.008/0.02，BF16：0.04/0.06，FP32：0.002/0.005。最终 FP16 性能矩阵中，优化输出相对 SDPA 的最大绝对误差为 0.0004883。另对 [prefill 尾块](results/memcheck_prefill.log)和 [decode 尾块](results/memcheck_decode.log)运行 Compute Sanitizer，均报告 0 errors；这只覆盖两组代表形状，并非所有输入的内存安全证明。

实测设备为 RTX 4090，环境为 Torch 2.8.0+cu128、Triton 3.4.0、CUDA 12.8。课程框架标注的 Torch 2.13.0、NineToothed 0.26.0 与本次环境不同；这里的结论仅代表已验证的环境。

## 稳态性能

以下均来自 [CUDA event 原始数据](results/event.json)，使用 FP16、D=64，排除编译和预热。表中“基线”指自写 Triton 基线，延迟单位为 μs。Decode 的 SDPA 包含 KV 拼接；precat 列单独排除拼接，比较时需区分口径。

| Prefill，B=4、H=32 | 基线 | 优化 | Torch SDPA | 相对基线加速 |
|---|---:|---:|---:|---:|
| L=128 | 40.960 | 17.408 | 21.504 | 2.35× |
| L=512 | 502.784 | 73.728 | 82.944 | 6.82× |
| L=1024 | 2080.768 | 244.736 | 262.144 | 8.50× |
| L=2048 | 8259.584 | 928.768 | 968.704 | 8.89× |

| Decode，B×H | T | 基线 | 优化 | Torch SDPA | SDPA precat |
|---|---:|---:|---:|---:|---:|
| 4×32 | 1024 | 57.344 | 58.368 | 121.856 | 62.464 |
| 4×32 | 16384 | 627.712 | 627.712 | 1867.776 | 642.048 |
| 1×1 | 1024 | 23.552 | 12.288 | 17.408 | 13.312 |
| 1×1 | 16384 | 304.128 | 18.432 | 34.816 | 25.600 |

我按 F=4BH·Lq·Lkv·D 计算 TFLOPS，仅计 QKᵀ 与 PV；有效带宽按“每份语义输入读取一次、输出写入一次”的字节数除以延迟估算。以下为优化版指标，带宽比例以 1008 GB/s 为分母，**不是实测 DRAM 带宽利用率**。该流量模型不计重复读取、中间张量和拼接开销，也不区分缓存命中；因此比例偏低不能单独证明访存效率低，跨算法比较仍应以相同口径的延迟为主。

| 场景 | TFLOPS | 有效 GB/s | 占标称带宽比例 |
|---|---:|---:|---:|
| Prefill，BH=128，L=128 | 30.840 | 481.882 | 47.81% |
| Prefill，BH=128，L=512 | 116.508 | 455.111 | 45.15% |
| Prefill，BH=128，L=1024 | 140.395 | 274.209 | 27.20% |
| Prefill，BH=128，L=2048 | 147.980 | 144.512 | 14.34% |
| Decode，BH=128，T=1024 | 0.575 | 576.000 | 57.14% |
| Decode，BH=128，T=16384 | 0.855 | 855.387 | 84.86% |
| Decode，BH=1，T=1024 | 0.021 | 21.375 | 2.12% |
| Decode，BH=1，T=16384 | 0.228 | 227.583 | 22.58% |

Prefill 随 L 增长获得更高计算吞吐，说明融合主要消除了二次规模中间结果的访存。Decode 单 head、T=16384 提速 16.50×，符合增加并行度的预期；BH=128 时则没有普遍收益：T=1024 略慢，T=16384 持平。此时基线已有较多并行 program，额外分段与归并难以降低主要的 KV 读取成本。

## Profiling 与结果边界

Nsight Systems 已采集预热后、由 CUDA profiler/NVTX 限定的执行区间。BH=128、L=1024 的 prefill [基线统计](results/prefill_triton_baseline_nsys.csv)显示，score、softmax、value 的平均 GPU 时间分别为 618.61、863.46、563.52 μs，合计 2045.59 μs；[优化统计](results/prefill_triton_nsys.csv)仅有一个平均 231.95 μs 的融合 kernel。独立 softmax 占基线时间最多，也支持消除分数/概率显存往返的优化方向。

BH=1、T=16384 的 decode [基线 kernel](results/decode_triton_baseline_nsys.csv)平均耗时 233.10 μs；[优化统计](results/decode_triton_nsys.csv)中 partial 与 merge 分别为 5.318、1.843 μs，每次调用两个 kernel。归并并非免费，但这组输入中提高并行度的收益足以覆盖它。这里比较的是 profiler 内的 kernel 时间，不能将其求和直接当作前表的 event 延迟；发射间隙与缓存状态也会影响完整调用的测量。

Nsight Compute 因 `ERR_NVGPUCTRPERM` 无法访问 GPU 性能计数器，原始错误保存在 [prefill_ncu.csv](results/prefill_ncu.csv)。因此本报告没有虚构 DRAM 吞吐、occupancy 或计数器利用率，瓶颈解释依据算法模型与实测延迟。

[CUDA Graph 数据](results/cudagraph.json)仅作补充：反复回放减少 CPU 发射间隙并重复访问热数据，例如 BH=128、T=1024 的 decode 得到 2848.03 有效 GB/s，即标称带宽的 282.54%。这反映缓存复用与估算口径，不能解释为 DRAM 超过物理带宽，也不能与 event 数据交叉计算加速比。调参和最终测试同样分别比较各自口径。完整对比见[性能图](results/performance.png)。
