# Attention 算子优化实验报告

## 1. 实验概况

本实验在单 GPU 上实现并优化 scaled dot-product attention：

$$O=\operatorname{softmax}\left(\frac{QK^{\mathsf T}}{\sqrt D}\right)V.$$

Prefill 的 Q/K/V 形状均为 [B,H,L,D]；decode 的 Q/K/V 为 [B,H,1,D]，另外接收长度为 T 的历史 KV。两条路径均按无 mask、无 dropout、非 causal 的接口计算，处理非整齐长度和维度，不修改输入。实现采用 Triton，PyTorch 的 Attention 仅用于结果和性能对照。

实验设备为 **RTX 4090，24 GB 显存、128 个 SM**；软件环境为 PyTorch 2.8.0、Triton 3.4.0、CUDA 12.8。性能实验使用 FP16 输入、FP32 累加，预热后以 CUDA Graph 重放计时，单位统一为 μs。标准对照显式选择 `SDPBackend.FLASH_ATTENTION`，即 PyTorch 内置的 FlashAttention-2（FA2）前向后端。Nsight Systems 用于分解各 kernel 的执行时间。

我的优化思路是先建立能解释数据流的基线，再根据结果逐轮调整：**prefill 从消除 L×L 中间矩阵入手，随后平衡 tile 复用和块内工作量；decode 从单 Query 的并行度不足入手，随后根据 head 数选择 KV 分段粒度。** 下文代码保留核心计算和配置，省略重复的指针构造及接口检查；消融表比较单轮配置，最终表比较完整实现。

## 2. Prefill 优化

### 2.1 起点：三核基线暴露出中间矩阵开销

**核心代码与结果**

基线将 QK、softmax 和 PV 分成三个 Triton kernel。调用结构如下，分数 Z 保存为 FP32，概率 P 保存为 FP16：

```python
Z = torch.empty((B, H, L, L), device=q.device, dtype=torch.float32)
P = torch.empty_like(Z, dtype=q.dtype)
score_kernel[grid_qk](q, k, Z, ...)       # Z = scale * QK^T
softmax_kernel[(B * H * L,)](Z, P, ...)   # P = softmax(Z)
value_kernel[grid_pv](P, v, out, ...)     # O = PV
```

固定 B×H=128、D=64，L=512、1024、2048 的完整调用延迟分别为 **468.637、2037.468、8214.656 μs**。对 L=1024 的基线进行 kernel 时间分解：

| 步骤 | Nsight 平均 GPU 时间 / μs | 时间占比 |
| --- | ---: | ---: |
| QK | 618.61 | 30.2% |
| softmax | 863.46 | 42.2% |
| PV | 563.52 | 27.5% |

**瓶颈分析**

单独的 softmax 比任一次矩阵乘都慢。原因不只是指数和归约运算，还包括整个分数矩阵的读取与概率矩阵的写回。Z 和 P 的总存储量为 6BHL² 字节；在上述 L=1024 的形状下占 **768 MiB**，各写入、读取一次就产生至少 **1.5 GiB** 的中间数据往返，而 Q/K/V/O 本体合计只有 64 MiB。

因此，首先提高两个 GEMM 的速度仍会留下大部分中间访存。下一步应当改变计算组织，让分数和概率在参与 PV 后立即被丢弃。

**解决方案：借鉴 FlashAttention 的 IO-aware 融合**

FlashAttention（FA）的关键是分块计算精确 Attention，同时用 online softmax 跨块维护归一化状态。它保留 O(L²D) 的算术量，但避免把完整的 L×L 中间矩阵写入显存。

我据此让一个 program 处理 M 行 Query，遍历全部 KV tile。在此基础上，初始融合版同时采用 FA2 的两项前向组织方式：一是保存未归一化输出，最后才除以分母；二是沿 Query 行分配 program，使同一个 head 也能在多个 SM 上并行。下一轮直接验证这套融合结构的整体效果。

### 2.2 第一轮：融合 QK、online softmax 与 PV

**核心代码与结果**

Q tile 在循环外加载；每次循环加载对应 K/V tile，并在片上更新行最大值 m、指数和 l、未归一化输出 u。下面用短变量名展示核心计算，`cols` 表示当前 KV tile 的逻辑位置：

```python
grid = (triton.cdiv(L, M), B * H)
# q: [M, BD], loaded once for this program
m = tl.full((M,), -float("inf"), tl.float32)
l = tl.zeros((M,), tl.float32)
u = tl.zeros((M, BD), tl.float32)
for start in range(0, L, N):
    # Load k: [BD, N] and v: [N, BD] with boundary masks.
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

初始配置为 M=64、N=64、4 warps、3 个流水级。B×H=128、D=64 时得到：

| L | 三核基线 / μs | 初始融合 / μs | 相对基线加速 |
| ---: | ---: | ---: | ---: |
| 512 | 468.637 | 66.315 | 7.07× |
| 1024 | 2037.468 | 239.071 | 8.52× |
| 2048 | 8214.656 | 945.614 | 8.69× |

**原理分析：融合为什么有效，还剩下什么问题？**

FA 的 online softmax 解决了“分块以后如何获得整行归一化结果”的问题。设新 tile 的分数为 S，新的最大值与状态满足：

$$m'=\max(m,\max_j S_j),\quad \alpha=e^{m-m'},\quad p_j=e^{S_j-m'}.$$

$$\ell'=\alpha\ell+\sum_jp_j,\qquad u'=\alpha u+pV,\qquad O=u/\ell.$$

α 将旧块的分子、分母转换到新的最大值基准。这样，分数 tile 在更新 u 后即可丢弃，softmax 不再要求保存完整一行或整个矩阵。

本实现进一步采用 **FA2 的延迟归一化**：循环内保存 u，而不是每轮生成已经归一化的 O；最终只执行一次 u/l，减少循环中的非矩阵乘操作。同时，网格提供 B×H×ceil(L/M) 个独立 program，每块只负责自己的输出行，不需要跨块合并。代码中的 exp2 配合 log2(e) 缩放；p 转为 FP16 后进入 `tl.dot`，使 QK 和 PV 都使用 Tensor Core，输出仍以 FP32 累加。

融合已经消除了主要中间流量，但每个 Query tile 仍需遍历完整 KV。忽略不同 program 间的缓存复用，FP16 KV 的请求字节数近似为：

$$Q_{KV}\approx 4BH\,\frac{L^2D}{M}.$$

此外，在 B×H=16、L=1024、D=128 时，初始融合版耗时 **96.227 μs**，而标准 FA2 为 **62.380 μs**。这说明实现了融合算法之后，块大小和块内工作分配仍然会影响性能。

**下一步方案**

先增大 M，让一次 KV 读取服务更多 Query 行；再单独改变 N 和流水级数，检查减少循环次数能否带来收益。M、N 的作用不同，应分别验证，而不是一起扩大。

### 2.3 第二轮：调整 tile，平衡复用与块的规模

**核心代码与结果**

保持融合核不变，仅通过 launch 配置改变 M、N、warp 数和流水级数：

```python
# config = (query tile M, KV tile N, warps W, pipeline stages S)
launch(q, k, v, out, scale, config=(M, N, W, S))
# Grid inside launch: (ceil(L / M), B * H)
```

固定 B×H=128、D=64，配置消融如下：

| M | N | W | S | L=512 / μs | L=2048 / μs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 64 | 4 | 3 | 93.751 | 1308.002 |
| 64 | 64 | 4 | 3 | 66.260 | 944.152 |
| 128 | 64 | 4 | 3 | **60.850** | **929.288** |
| 64 | 128 | 4 | 3 | 73.112 | 1055.470 |
| 128 | 64 | 8 | 3 | 64.578 | 982.892 |
| 64 | 64 | 4 | 2 | 65.098 | 967.450 |

**瓶颈分析**

M 从 32 增到 64、再增到 128，延迟持续下降，说明更多 Query 行共享一次 KV 加载确实有效。但 L=2048 时，M=64 到 128 只再改善约 1.6%：M 增大也会扩大 M×D 的输出累加状态，并减少可调度的 Query tile 数，复用收益逐渐递减。

固定 M=64，把 N 从 64 增到 128，L=512 反而慢约 10.3%。N 增大虽然减少循环次数，却不减少遍历整条 KV 的请求总量，还会扩大 M×N 分数块和 K/V tile。因此我保留 N=64。S=2 在短一些的序列上略好，L=2048 时则慢于 S=3，最终选用 S=3。

**下一步方案**

D=64 下采用 M=128、N=64、W=4、S=3。但累加状态还与 D 成正比，不能将这套配置直接推广到更宽的 head。下一轮固定较大的 M，重点检查 D=128 时需要多少 warp 来分担工作。

### 2.4 第三轮：根据 head dimension 调整 warp 数

**核心代码与结果**

在 B×H=16、L=1024、D=128 下，先改变 M，再在 M=128 时只改变 warp 数：

```python
launch(q, k, v, out, scale, config=(64,  64, 4, 3))
launch(q, k, v, out, scale, config=(128, 64, 4, 3))
launch(q, k, v, out, scale, config=(128, 64, 8, 3))
```

| M | N | W | S | 延迟 / μs |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 64 | 4 | 3 | 96.047 |
| 64 | 64 | 4 | 3 | 80.022 |
| 128 | 64 | 4 | 3 | 93.164 |
| 128 | 64 | 8 | 3 | **59.059** |

**瓶颈分析与反馈**

M 从 64 增到 128 后，延迟从 80.022 增至 93.164 μs，说明仅增加复用已经不够。M=D=128 时，u 有 16384 个 FP32 元素；按逻辑工作量平均分摊，4 warps 的 128 个线程需要每线程承担 128 个元素，8 warps 则降为 64 个。保持 M/N 不变，增加到 8 warps 后延迟下降 **36.6%**，说明宽 D 下需要重新平衡块内工作量。

这与 FA2 强调的 **warp 间工作划分** 相呼应。FA2 的 sliced-Q 让不同 warp 负责不同 Query 行、共享所需 K/V，从而减少对同一输出的跨 warp 合并。本实验在 Triton 中通过 tile 与 warp 数调节工作分配，具体线程布局交给编译器生成；这里的拓展重点是按 D 选择合适的配置，而不是只增加线程数量。

**收敛后的配置与剩余优化空间**

最终在 L≥512 时，D≤64 使用 M=128、N=64、W=4；64<D≤128 使用相同 tile 和 W=8，流水级均为 3。较短序列保留较小的 Query tile。后续可以把 B×H 也纳入配置：head 很少时，M 过大可能减少跨 SM 并行度；还可检查生成代码的 sliced-Q 布局和 warp 间数据交换，继续降低块内通信成本。

### 2.5 Prefill 最终实验结果

以下完整实现对照采用同一组测量，标准 FA2 通过 `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` 显式选择。

| B×H / L / D | 三核基线 / μs | 初始融合 / μs | 最终版本 / μs | 标准 FA2 / μs |
| --- | ---: | ---: | ---: | ---: |
| 128 / 128 / 64 | 22.881 | 6.516 | 6.521 | 6.566 |
| 128 / 512 / 64 | 468.637 | 66.315 | 60.661 | 63.112 |
| 128 / 1024 / 64 | 2037.468 | 239.071 | 234.809 | 238.668 |
| 128 / 2048 / 64 | 8214.656 | 945.614 | 941.541 | 966.571 |
| 16 / 1024 / 128 | 188.308 | 96.227 | 58.474 | 62.380 |

L=2048、D=64 时，最终版本相对三核基线提速 **8.72 倍**，其中绝大部分来自融合；初始融合与最终版本已比较接近。D=128 时，配置调整使初始融合版再快 **1.65 倍**，说明优化重点需要随块内状态规模变化。

按 4BHL²D 计算，最终版本在 B×H=128、L=2048、D=64 时达到 **145.97 TFLOPS**；在 B×H=16、L=1024、D=128 时达到 **146.90 TFLOPS**。与标准 FA2 相比，所测形状下已经达到接近的前向性能：算法层面的融合解决了主要访存问题，随后配置调整改善了宽 D 场景的执行效率。

## 3. Decode 优化

### 3.1 起点与局部调整：单 program 流式读取 KV

**核心代码与结果**

Decode 基线已经采用 online softmax：每个 head 由一个 program 顺序遍历 KV，不保存完整分数向量。与 prefill 的矩阵乘不同，这里用 `tl.sum` 完成 QK 和 PV 的向量归约。历史 KV 与当前 token 直接按逻辑位置读取，这一数据路径在基线和优化版中共用。

```python
# One program per head; q and new_k/new_v are loaded once.
for start in range(0, T + 1, BLOCK_N):
    n = start + tl.arange(0, BLOCK_N)
    # Read past_k/past_v for n < T; select new KV for n == T.
    k = tl.where(n[:, None] == T, new_k[None, :], past_k_tile)
    v = tl.where(n[:, None] == T, new_v[None, :], past_v_tile)
    z = tl.sum(k * q[None, :], axis=1) * (scale * LOG2E)
    z = tl.where(n < T + 1, z, -float("inf"))
    m_new = tl.maximum(m, tl.max(z, axis=0))
    alpha = tl.exp2(m - m_new)
    p = tl.exp2(z - m_new)
    l = alpha * l + tl.sum(p, axis=0)
    u = alpha * u + tl.sum(p[:, None] * v, axis=0)
    m = m_new
out = u / l
```

固定 B×H=1、T=16384、D=64，仅将 KV tile 长度 BLOCK_N（下表简写 BN）从 64 改为 128：

| 策略 | program 数 | 延迟 / μs |
| --- | ---: | ---: |
| 单 program，BN=64 | 1 | 218.907 |
| 单 program，BN=128 | 1 | 155.245 |

**瓶颈分析**

BN 翻倍减少了循环次数，获得约 1.41 倍加速，但整个 head 仍然只有一个 program。RTX 4090 有 128 个 SM，单 Query 无法像 prefill 那样沿 Query 行产生大量独立任务；继续扩大单个 tile，也无法解决这个并行度问题。

**下一步方案：从分块遍历扩展为分块并行**

保留 BN=128，将不同 KV 区间交给不同 program。这里借鉴的是 FA online softmax 状态的可组合性：每段只需输出局部最大值、指数和与输出分子，即可在第二个 kernel 中恢复全局结果。

它与 FA2 的 Query 分块不同。Prefill 的每块负责独立输出行，块间无需归并；decode 的所有 KV 段都为同一 Query 行作贡献，因此本次扩展必须额外设计稳定合并。

### 3.2 第一轮：沿 KV 分段并行，合并局部状态

**核心代码与结果**

将网格扩为 `(B×H, splits)`，每个 program 只遍历自己的区间。段内仍使用上一节的 online softmax，输出 m、l、u：

```python
head, split = tl.program_id(0), tl.program_id(1)
begin = split * PARTITION
end = tl.minimum(begin + PARTITION, T + 1)
for start in range(begin, end, BLOCK_N):
    # Load this KV tile; mask n < end and d < D.
    # Update local m, l, u using the same recurrence.
    ...
partial_id = head * SPLITS + split
tl.store(PARTIAL + partial_id * D + d, u, d < D)
tl.store(MAXIMUM + partial_id, m)
tl.store(DENOMINATOR + partial_id, l)
```

第二个 kernel 读取各段状态，将它们归约为同一个输出：

```python
weights = tl.exp2(maxima - tl.max(maxima, axis=0))
denominator = tl.sum(denominators * weights, axis=0)
result = tl.sum(partials * weights[:, None], axis=0) / denominator
tl.store(O + head * D + d, result, d < D)
```

仍固定 B×H=1、T=16384、D=64、BN=128，先选择每段 P=1024：

| 策略 | partial program 数 | 完整调用延迟 / μs |
| --- | ---: | ---: |
| 不切分 | 1 | 155.245 |
| P=1024，含归并 | 17 | 17.009 |

**原理分析与当前不足**

各段以自己的最大值计算指数，不能直接相加。若第 r 段的状态为 m_r、l_r、u_r，则先求全局最大值，再换算各段的权重：

$$m_*=\max_r m_r,\quad w_r=e^{m_r-m_*},\quad O=\frac{\sum_rw_ru_r}{\sum_rw_r\ell_r}.$$

代码中的最大值已换算成以 2 为底的分数单位，因此使用 exp2。合并只涉及每段 D+2 个 FP32 数，不需要存储整条 score 向量。这使 online softmax 从“一个 program 内的顺序递推”扩展为“多个 program 独立计算后再归约”。

延迟从 155.245 降到 17.009 μs，说明即使增加了归并，跨 SM 并行的收益仍远大于其成本。不过 P=1024 只产生 17 个 program，并行度仍有提高空间。

**下一步方案**

继续缩小 P，让更多 program 同时读取不同 KV 区间，并把归并时间计入整体延迟。与此同时增加 head 数作对照，判断这种切分是否只对小 B×H 有利。

### 3.3 第二轮：细化分段，并按 head 数调整策略

**核心代码与结果**

保持 kernel 和 BN 不变，先对每段长度做受控比较：

```python
for partition in (1024, 512, 256):
    launch(q, k, v, past_k, past_v, out, scale,
           split_size=partition, block_n=128)
```

B×H=1、T=16384、D=64 时：

| 每段长度 P | partial program 数 | 含归并延迟 / μs |
| ---: | ---: | ---: |
| 1024 | 17 | 17.009 |
| 512 | 33 | 10.504 |
| 256 | 65 | **6.340** |

再保持 T=16384、D=64，把 B×H 改为 128：

| 策略（BN=128） | 不切分 | P=1024 | P=512 | P=256 |
| --- | ---: | ---: | ---: | ---: |
| 延迟 / μs | **563.157** | 567.642 | 571.623 | 576.969 |

**瓶颈分析与反馈**

单 head 时，P 从 1024 缩小到 256 又快 **2.68 倍**；65 段的中间状态在 D=64 时只有约 16.8 KiB，以少量额外状态换来了更多 SM 并行。

但 B×H=128 时，不切分已经有 128 个 program。P=256 将任务数增至 8320，却不减少必须读取的 KV，反而增加调度和归并成本。这组 KV 约为 536.9 MB，按 1008 GB/s 计算的理想读取时间约 **532.6 μs**，接近实测延迟。此时主导因素已经从并行度转为大规模 KV 读取。

**解决方案：让分段粒度随 B×H 改变**

我据此采用下面的配置规则：小 head 数允许更细的分段，大 head 数采用较粗分段；短 cache 保留单 kernel。每段大小根据历史长度 T 计算，当前 token 再通过尾部 mask 纳入：

```python
target = max(1, min(128, triton.cdiv(512, B * H)))
if T + 1 < 512 or target == 1:
    partition = T + 1
else:
    partition = max(256, triton.next_power_of_2(
        triton.cdiv(T, target)))
splits = triton.cdiv(T + 1, partition)
```

第一版规则将目标分段数限制为 32，并用 T+1 向二次幂取整，导致单 head、T=16384 时选出 P=1024。提高目标分段数并按 T 取整后，最终选择 P=256。相同 T 下，B×H=128 则选用 P=4096 的粗分段，避免将单 head 的细分策略机械推广。

剩余优化空间也由这组反馈确定：大 head、长 cache 可尝试直接关闭 split；单 head 可继续比较 P=128 与其归并成本。对于频繁调用，还可复用 partial 缓冲区，减少输出状态的分配与管理开销。

### 3.4 Decode 最终实验结果

本实验使用的 PyTorch FA2 对照接口接收统一的 K/V 张量，因此分别测量“提前拼接好 KV”与“将两次 `torch.cat` 计入调用”的情况。本实现从基线开始直接读取分离的历史 KV 和当前 token。

| B×H / T / D | 顺序基线 / μs | 初始 split / μs | 最终版本 / μs | FA2 已拼接 / μs | FA2 含拼接 / μs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 1024 / 64 | 15.044 | 5.728 | 5.727 | 8.169 | 10.741 |
| 1 / 16384 / 64 | 218.603 | 17.023 | 6.329 | 15.684 | 23.059 |
| 128 / 1024 / 64 | 15.815 | 12.392 | 11.800 | 28.389 | 62.118 |
| 128 / 16384 / 64 | 564.050 | 565.215 | 564.434 | 577.891 | 1797.535 |

单 head、T=16384 时，最终版本相对顺序基线快 **34.54 倍**，相对已拼接的标准 FA2 快 **2.48 倍**。这一过程可分为两个主要收益来源：先通过 split-KV 把工作从一个 program 分给多个 SM，再通过更合适的 P 提高并行度。

B×H=128、T=16384 时，最终版本与自身顺序基线基本持平，相对“含拼接 FA2”的优势主要来自避免复制 KV。该场景按 4BH(T+1)D 计算为 **0.951 TFLOPS**；按必要输入输出字节数除以延迟计算，有效带宽为 **951.28 GB/s**，约为标称带宽的 **94.37%**。这一流量模型与实验共同表明：小 head 应优先补足并行度，大 head、长 cache 则应优先减少数据移动和额外调度。

### 参考资料

1. Tri Dao 等. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS, 2022, arXiv:2205.14135.
2. Tri Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. 2023, arXiv:2307.08691，第 3 节.
3. PyTorch 2.8 文档：scaled_dot_product_attention、sdpa_kernel 与 SDPBackend.FLASH_ATTENTION.
