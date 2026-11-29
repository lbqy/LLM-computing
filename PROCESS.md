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
- 首个正确性里程碑已提交并推送 GitHub：`2157e84`。
- 有界调参共 66 个配置，64 个通过正确性并完成计时，2 个 D=128、大 N 配置因共享内存超限被拒绝；失败记录单独保存。扩大 prefill 查询块，decode 按历史长度取整避免新 token 导致分区翻倍，并增加小 head 场景分区上限。
- 新配置回归：80/80 测试通过；事件计时与 CUDA Graph 各保存 46 项结果。事件计时 L=2048 的 prefill 为 928.768 us（147.98 TFLOPS），自写基线 8259.584 us；单 head T=16384 decode 为 18.432 us，基线 304.128 us。大 head 长 cache 的 split 额外收益接近零。
- 最终 Nsight Systems 四组对照已采集：prefill 从三核转为一核；decode 增加 merge，但主核时间大幅下降。两组尾块 Compute Sanitizer 检查均为 0 errors。
- `REPORT.md`、`TUTORIAL.md` 与两套性能图已完成并核对原始数据；负 scale 基准入口和 `main.py` 的两个阶段也通过补充运行。凭证文件始终不纳入 Git 或远程同步。
- 交接入口：`python -m pytest -q tests/test_attention.py`；`python benchmarks/benchmark_attention.py`；`bash benchmarks/run_profiles.sh`。Python 可执行路径为 `/root/miniconda3/bin/python`，详见教程。
- 尚需本人处理：核实并签署 Honor Code、填写姓名学号和提交目录名。NCU 计数器采集需宿主机管理员开放权限；课程声明的其他依赖组合未验证。

## 报告重写

- 按反馈重写报告为“瓶颈分析—优化假设—消融结果—反馈调整—最终对照”，说明 FA 的 IO-aware 融合、FA2 的延迟归一化及 Query 维并行，以及 decode split-KV 的区别。
- 新增显式强制 `SDPBackend.FLASH_ATTENTION` 的标准 FA2 对照，实际执行算子已确认；数据保存为 `results/fa_reference.json`，与旧自动 SDPA 测量区分。
- 报告嵌入关键代码、公式、消融表和最终性能表；移除环境故障、测试计数及外链。PDF 生成入口为 `scripts/build_report_pdf.py`，最终交付 `output/pdf/Attention_Report.pdf`。
- 最终 PDF 为 6 页，已逐页渲染检查中文、公式、代码和表格；补测数据与报告数值已核对，文件内无超链接依赖。
