# Attention 算子优化：从消除中间矩阵到补足并行度

## 1. 优化路线与 FlashAttention 的关系

本作业计算非 causal 的 scaled dot-product attention。Prefill 的 Q/K/V 为 [B,H,L,D]；decode 只有一个 Query，并读取长度为 T 的历史 KV 和当前 token。我用 Triton 实现两条路径：**prefill 先减少二次规模的显存往返，再调整 tile 与 warp 分工；decode 先解决单 Query 并行度不足，再根据 head 数调整分段粒度。**

### 我具体采用了哪些 FA / FA2 思路？

Prefill 是采用 FA/FA2 前向核心思想的自定义实现。[1][2] 与论文的对应关系如下。

| 思路 | 本次实现 | 解决的问题 |
| --- | --- | --- |
| FA：分块融合与 online softmax | QK、softmax、PV 在同一 kernel 内完成 | 不再把完整 L×L 分数和概率矩阵写入显存 |
| FA2：推迟输出归一化 | 保存未归一化输出 u，遍历完 KV 后只做一次 u/l | 减少每轮对 M×D 输出的除法和缩放 |
| FA2：沿 Query 长度并行 | 每个 program 独占 M 行 Q，网格为 (ceil(L/M), B×H) | 同一 head 也能分配到多个 SM，无需跨块合并 |
| FA2：warp 间工作划分 | 本次调节 warp 数，具体线程布局由 Triton 生成 | 进一步检查和控制 sliced-Q 布局与 warp 间通信 |
| Decode：split-KV | 不同 program 处理不同 KV 段，再归约局部状态 | Query 长度为 1 时，改用 KV 维度创造并行度 |

FA2 的 Query 分块与 decode 的 KV 分段作用不同：前者每块产生独立输出行；后者多个块共同计算同一行，必须增加一次合并。下面的实验围绕这个差别展开。

### 起点：为什么不先优化三核中的矩阵乘？

我的基线依次执行 QK^T、softmax、PV。它把分数存成 FP32、概率存成 FP16，因此中间存储为 6BHL² 字节。在 B×H=128、L=1024 时，两个中间张量合计 **768 MiB**；各写一次、读一次，就产生至少 **1.5 GiB** 的往返，而 Q/K/V/O 本身合计只有 64 MiB。

同一形状的 Nsight Systems 核时间进一步说明了优化优先级：

| 基线步骤 | 平均 GPU 时间 / μs | 时间占比 |
| --- | ---: | ---: |
| QK^T | 618.61 | 30.2% |
| softmax | 863.46 | 42.2% |
| PV | 563.52 | 27.5% |

**单独 softmax 比任一次矩阵乘都慢。** 因此第一轮先消除分数和概率的显存往返；仅提高 GEMM 吞吐，仍然保留了最昂贵的数据流。

<!-- pagebreak -->

## 2. 第一轮：融合 prefill，并把归一化留到最后

每个 program 将 M 行 Q 保留在片上，依次读取 N 行 K/V。难点是 softmax 的分母依赖整行：不能对每个 tile 独立归一化后直接相加。我为每行维护最大值 m、指数和 l，以及未归一化输出 u。

设当前 tile 的分数为 S=sQK^T，更新为：

$$m' = \max(m,\max_j S_j),\quad \alpha=\exp(m-m'),\quad p_j=\exp(S_j-m')$$

$$\ell'=\alpha\ell+\sum_jp_j,\qquad u'=\alpha u+pV,\qquad O=u/\ell$$

这里的 α 把历史结果换算到新的最大值基准，使所有 tile 的分子、分母可以累加。**只在最后除以 l**，是本实现采用的 FA2 式累加方式；分块过程中保留 u，避免反复生成已归一化的输出。

### 核心代码：状态留在片上，矩阵乘交给 Tensor Core

下面保留实际计算顺序，用短变量名表示 tile，省略指针构造。所有行统计和输出累加均为 FP32。

```python
# One program owns M query rows; q is loaded once.
m = tl.full((M,), -float("inf"), tl.float32)
l = tl.zeros((M,), tl.float32)
u = tl.zeros((M, BD), tl.float32)
for start in range(0, L, N):
    # k: [BD, N], v: [N, BD], loaded with tail masks
    scores = tl.dot(q, k) * (scale * 1.4426950408889634)
    scores = tl.where(cols[None, :] < L, scores, -float("inf"))
    m_new = tl.maximum(m, tl.max(scores, axis=1))
    alpha = tl.exp2(m - m_new)
    p = tl.exp2(scores - m_new[:, None])
    l = alpha * l + tl.sum(p, axis=1)
    u = tl.dot(p.to(v.dtype), v, u * alpha[:, None])
    m = m_new
out = u / l[:, None]
```

代码用 exp2，因而将分数乘以 log2e；两次 `tl.dot` 使用 FP16 输入和 FP32 累加。中间概率在进入第二次矩阵乘时转换为 FP16，使 PV 同样使用 Tensor Core。Q、K、V 的长度和维度尾部在加载时置零，分数的越界列则置为负无穷。

### 第一轮结果与下一步问题

在 B×H=128、L=1024、D=64 下，保持初始 tile 为 M=64、N=64，CUDA Graph 延迟从三核基线的 **2037.47 μs 降到 239.07 μs，提速 8.52 倍**。融合没有减少两个矩阵乘的算术量，收益来自改变数据流和消除单独的 softmax kernel。

接下来仍有重复工作：不同 Query tile 都要遍历完整 KV。忽略跨 program 缓存复用，FP16 KV 的总请求字节数近似为：

$$Q_{KV}\approx 4BH\,\frac{L^2D}{M}$$

这给出第二轮假设：**增大 M 可以让同一份 KV 服务更多 Query 行；增大 N 只减少循环次数，并不会同样减少完整遍历的 KV 请求总量。** 两个参数应分别验证。

<!-- pagebreak -->

## 3. 第二轮：先提高复用，再根据 D 调整 warp 数

### 先改 M，再检验 N 与流水级数

下面固定 B×H=128、D=64，逐项改变配置。M/N 分别是 Query/KV tile 长度，W 是 warp 数，S 是流水级数。所有配置均使用 CUDA Graph 计时，单位 μs。

| M | N | W | S | L=512 | L=2048 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 64 | 4 | 3 | 93.751 | 1308.002 |
| 64 | 64 | 4 | 3 | 66.260 | 944.152 |
| 128 | 64 | 4 | 3 | **60.850** | **929.288** |
| 64 | 128 | 4 | 3 | 73.112 | 1055.470 |
| 128 | 64 | 8 | 3 | 64.578 | 982.892 |
| 64 | 64 | 4 | 2 | 65.098 | 967.450 |

M 从 32 增至 64，再增至 128，L=512 的延迟持续下降，符合 KV 复用的预期。但 L=2048 时，M=64 到 128 只再改善约 1.6%，收益已经递减：每个 program 的输出累加状态随 MD 增长，而 program 数随 M 增大而减少。

固定 M=64，把 N 从 64 增到 128，L=512 反而慢约 10.3%。更大的 N 扩大了分数 tile 和 K/V tile，却没有减少上述总 KV 请求量。因此我保留 N=64。S=2 在 L=512 稍好，到了 L=2048 则比 S=3 慢；最终选择对长序列更合适的 S=3。

### 反馈调整：D=128 时，直接沿用 4 warps 不合适

再固定 B×H=16、L=1024、D=128：

| M | N | W | S | 延迟 / μs |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 64 | 4 | 3 | 96.047 |
| 64 | 64 | 4 | 3 | 80.022 |
| 128 | 64 | 4 | 3 | 93.164 |
| 128 | 64 | 8 | 3 | **59.059** |

这里 M 从 64 增至 128 反而变慢。我据此把关注点从“提高复用”转向“每个 program 的工作如何分给线程”。M=D=128 时，u 有 16384 个 FP32 元素；平均分到 4 warps 的 128 个线程是每线程 128 个元素，8 warps 则是 64 个。这是工作量模型，具体分配由编译器完成。

保持 M/N 不变，只将 W 从 4 改为 8，延迟从 93.164 降到 59.059 μs，下降 **36.6%**。因此最终对长序列采用两组配置：D≤64 用 M=128、N=64、W=4；64<D≤128 用 M=128、N=64、W=8。

这一轮的关键结论是：**tile 大小决定数据复用，warp 数决定块内工作分配；二者要一起随 D 调整。** 后续可以把 B×H 也加入配置策略：head 很少时，过大的 M 会减少 Query tile 数，可能先损失 SM 并行度。

<!-- pagebreak -->

## 4. Decode：Query 只有一行，改从 KV 维度取得并行度

Prefill 可以将不同 Query 行交给不同 program；decode 的 Query 长度只有 1，这条并行轴消失了。如果仍让一个 program 处理一个 head，B×H=1 时只有一个 program，无法利用 RTX 4090 的 128 个 SM。把 KV tile 加宽虽然能减少循环，却不会增加参与工作的 SM。

因此，我把历史 KV 分成多个独立区间，每段计算自己的最大值 m_r、指数和 l_r、未归一化输出 u_r。第二个 kernel 将它们换算到同一个最大值基准后合并：

$$m_*=\max_r m_r,\qquad w_r=\exp(m_r-m_*)$$

$$O=\frac{\sum_r w_r u_r}{\sum_r w_r\ell_r}$$

每段只写 D+2 个 FP32 数。P=256、T=16384、D=64 时，一共 65 段，中间状态约 16.8 KiB；这笔额外读写换来了跨 SM 并行执行。

### 核心代码：直接读分离 KV，再稳定合并

第一段代码在 partial kernel 中把逻辑位置 T 映射到当前 token，因此不需要先复制整个 cache 做拼接。

```python
head, split = tl.program_id(0), tl.program_id(1)
begin = split * PARTITION
end = tl.minimum(begin + PARTITION, T + 1)
for start in range(begin, end, BLOCK_N):
    n = start + tl.arange(0, BLOCK_N)
    mask = (n[:, None] < T) & (n[:, None] < end)
    mask &= d[None, :] < D
    k = tl.load(PAST_K + offsets, mask, other=0).to(tl.float32)
    v = tl.load(PAST_V + offsets, mask, other=0).to(tl.float32)
    k = tl.where(n[:, None] == T, new_k[None, :], k)
    v = tl.where(n[:, None] == T, new_v[None, :], v)
    scores = tl.sum(k * q[None, :], axis=1) * (scale * LOG2E)
    # Apply n < end, then update this split's m, l, u.
```

归并 kernel 中，m 已经采用以 2 为底的分数单位，故权重用 exp2：

```python
weights = tl.exp2(maxima - tl.max(maxima, axis=0))
denominator = tl.sum(denominators * weights, axis=0)
result = tl.sum(partials * weights[:, None], axis=0) / denominator
tl.store(O + head * D + d, result, d < D)
```

Decode 的 QK 和 PV 都是向量归约，本实现使用 `tl.sum`。这里主要争取的是 KV 读取的并行度；继续套用 prefill 的大矩阵 tile，不能解决“只有一个 Query”的调度问题。较短 cache 则保留单 kernel，省去归并的固定成本。

<!-- pagebreak -->

## 5. 第三轮：用实验选择 KV 分段，而不是越分越细

### 单 head：真正的收益来自增加 program 数

固定 B×H=1、T=16384、D=64，下面同时比较 KV tile 长度 BN 与每段长度 P。分段项计入 partial 与 merge 两步，不切分项使用单 kernel，单位 μs。

| 每段长度 P | BN=64 | BN=128 | partial program 数 |
| --- | ---: | ---: | ---: |
| 整个 cache | 218.907 | 155.245 | 1 |
| 1024 | 20.305 | 17.009 | 17 |
| 512 | 11.537 | 10.504 | 33 |
| 256 | 7.189 | **6.340** | 65 |

只把 BN 从 64 改为 128，时间降到 155.245 μs，但仍只有一个 program。引入 P=1024 的切分后，时间降到 17.009 μs；再把 P 缩小到 256，增加到 65 个 program，进一步降到 6.340 μs。**切分带来的收益远大于只修改单个 program 内的 tile。**

这也解释了对第一版分段策略的调整：原先限制目标分段数为 32，并按 T+1 向二次幂取整。在 T=16384 时，它选出 P=1024。最终我提高小 head 场景的目标分段数，并按历史长度 T 决定 P，让当前 token 通过尾部 mask 加入，得到 P=256。相同输入在这一步又快约 **2.68 倍**。

```python
target = max(1, min(128, triton.cdiv(512, B * H)))
if T + 1 < 512 or target == 1:
    partition = T + 1
else:
    partition = max(256, triton.next_power_of_2(
        triton.cdiv(T, target)))
splits = triton.cdiv(T + 1, partition)
```

### 反向验证：head 很多时，细分反而增加成本

保持 T=16384、D=64，把 B×H 改为 128：

| 策略（BN=128） | 不切分 | P=1024 | P=512 | P=256 |
| --- | ---: | ---: | ---: | ---: |
| 延迟 / μs | **563.157** | 567.642 | 571.623 | 576.969 |

此时不切分已经有 128 个 program。细分到 P=256 会产生 8320 个 partial program，却不能减少必须读取的 KV，反而增加中间状态和调度开销。因此最终规则会随 B×H 增大选择更粗的分段，而不会把单 head 的 P=256 套到所有形状。

这组 KV 约为 536.9 MB，以 1008 GB/s 计算，理想读取时间约 **532.6 μs**；实测最终调用约 564.4 μs，已接近这个流量下界。下一步更值得尝试的是大 head 场景直接取消 split、复用 partial 缓冲区；单 head 则可继续比较 P=128，并检查额外归并是否抵消并行收益。

<!-- pagebreak -->

## 6. 最终结果：与标准 FlashAttention-2 实现比较

最终对照使用 RTX 4090、FP16、非 causal 前向计算，表内均为预热后的 CUDA Graph 延迟，单位 μs。标准对照为 **PyTorch 2.8 内置 FlashAttention-2 后端**[3]：通过 `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 显式选择，执行算子确认为 `_scaled_dot_product_flash_attention`。

### Prefill：融合是主要收益，调参使宽 D 的实现更接近硬件特点

| B×H / L / D | 三核基线 | 初始融合 | 最终版本 | 标准 FA2 |
| --- | ---: | ---: | ---: | ---: |
| 128 / 128 / 64 | 22.881 | 6.516 | 6.521 | 6.566 |
| 128 / 512 / 64 | 468.637 | 66.315 | 60.661 | 63.112 |
| 128 / 1024 / 64 | 2037.468 | 239.071 | 234.809 | 238.668 |
| 128 / 2048 / 64 | 8214.656 | 945.614 | 941.541 | 966.571 |
| 16 / 1024 / 128 | 188.308 | 96.227 | 58.474 | 62.380 |

L=2048 时，相对三核基线提速 **8.72 倍**，主要来自融合；标准 FA2 也采用同类数据流，因此最终两者性能接近。D=128 的配置调整则使初始融合版本再快 **1.65 倍**，体现了按累加状态规模调整 warp 数的价值。

### Decode：区分算子本身与分离 cache 接口的成本

FA2“已拼接”列在计时前准备连续 KV；“含拼接”列将两次 `torch.cat` 放入计时。本实现直接读取分离的历史/当前 KV。

| B×H / T / D | 顺序基线 | 初始 split | 最终版本 | FA2 已拼接 | FA2 含拼接 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 1024 / 64 | 15.044 | 5.728 | 5.727 | 8.169 | 10.741 |
| 1 / 16384 / 64 | 218.603 | 17.023 | 6.329 | 15.684 | 23.059 |
| 128 / 1024 / 64 | 15.815 | 12.392 | 11.800 | 28.389 | 62.118 |
| 128 / 16384 / 64 | 564.050 | 565.215 | 564.434 | 577.891 | 1797.535 |

单 head 长 cache 时，最终实现相对顺序基线快 **34.54 倍**，相对已拼接 FA2 快 **2.48 倍**；大 head 长 cache 时，split 的额外收益消失。此时相对“含拼接 FA2”的优势主要来自避免复制 KV，而不是 Attention 算术更快。

吞吐按 4BH·Lq·Lkv·D 计算：prefill 在 L=2048、D=64 时为 **145.97 TFLOPS**，L=1024、D=128 时为 **146.90 TFLOPS**。大 head 长 cache 的 decode 为 **0.951 TFLOPS**，按必要输入输出字节数计算的有效带宽为 **951.28 GB/s**，相当于标称带宽的 **94.37%**。后者是字节量/时间的流量模型，说明该场景继续增加算术并行度的空间已经很小。

### 参考资料

[1] Tri Dao 等. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS, 2022, arXiv:2205.14135.

[2] Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023, arXiv:2307.08691, 第 3 节.

[3] PyTorch 2.8 文档. scaled_dot_product_attention；sdpa_kernel 与 SDPBackend.FLASH_ATTENTION.
