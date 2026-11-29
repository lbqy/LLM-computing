# 开发进度

## 2026-11-29

- 已阅读作业源文档，选择 Triton；要求实现非 causal prefill 与分离 KV cache 的 decode，各保留优化前后实现。
- 初始框架两个 Triton kernel 和适配层均未实现；测试入口还存在可选依赖强制导入、失败不返回错误、decode 比较计时范围不一致的问题。
- 正在检查远程 GPU/软件环境，并并行实现两个 kernel。计划覆盖尾块、空 cache、自定义 scale、输入不变及数值稳定性，再进行稳态计时和 Nsight 分析。
- 当前目录未初始化 Git；敏感配置 CODEX.md 与本机工具目录已加入忽略规则。
- 已连接 RTX 4090（24GB），独立远程目录 `/root/attention_triton_hw2`；已有 Torch 2.8.0+cu128、Triton 3.4.0、Python 3.12.3。课程声明版本未验证；保留原依赖并新增实测 `requirements-triton.txt`。
- 两阶段及基线已实现，首轮 72 用例中 60 通过；另 12 个零/负 scale 的自定义结果均通过 FP32 数学参考，但默认 Torch SDPA 返回 NaN。正在独立复现并以数学后端交叉核对，不调整算子去迎合 NaN。
- NCU 实际运行遇到宿主机 `ERR_NVGPUCTRPERM`（`RmProfilingAdminOnly=1`），不能获取 DRAM/SM 硬件计数器；转用 Nsight Systems 时间线及明确标注的有效带宽模型。
- 扩展后 80 项 GPU 正确性测试全部通过（含 D=257 和额外分区尾部）。独立 SDPA 诊断确认异常依赖 dtype/形状：默认后端 18 组中 5 组非有限，数学后端 18 组均正常。
- Nsight Systems 成功采集预热后 prefill kernel 时间线；正在执行有界配置实验，随后生成最终性能表及报告。
