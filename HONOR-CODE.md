# Honor Code 与资料使用说明

## 实际使用情况

本项目由使用者委托 OpenAI Codex 协助完成，包括作业要求梳理、Triton 代码编写、测试、性能分析和文档草拟。不得将这份说明改成“完全未使用工具或参考资料”。使用者需理解实现，并根据课程对 AI 辅助的具体规定确认可以提交。

- 直接依据：课程提供的 `homework_pdf/homework.tex`、PDF 和初始代码框架。
- 报告修订时对照原论文：Dao 等《FlashAttention》（NeurIPS 2022，arXiv:2205.14135）、Dao《FlashAttention-2》（2023，arXiv:2307.08691，第 3 节），用于准确说明本实现的算法对应关系。另参照 PyTorch 2.8 SDPA 文档，新增显式强制 FLASH_ATTENTION 后端的性能对照。
- 算法思路：作业文档提供的 online softmax 递推、prefill 分块与 decode 分块归约建议；本项目独立写出对应 kernel，没有把现成 Attention 库作为最终算子。
- Triton 官方 API 核对：[tl.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)、[tl.load](https://triton-lang.org/main/python-api/generated/triton.language.load.html)、[tl.exp2](https://triton-lang.org/main/python-api/generated/triton.language.exp2.html)、[tl.range](https://triton-lang.org/main/python-api/generated/triton.language.range.html)。用于检查矩阵乘、mask、指数和循环语义，未复制完整 Attention 示例。
- 计时方法：[do_bench](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html)、[do_bench_cudagraph](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench_cudagraph.html)。用于确认预热与分位数计时接口。
- GPU 理论带宽参考：[NVIDIA Ada 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)，RTX 4090 标称 1008 GB/s。本次只能取得有效带宽模型和 Nsight Systems 时间线；DRAM 硬件计数器因权限限制未取得。
- 环境和分析命令核对：[PyTorch 历史版本安装](https://pytorch.org/get-started/previous-versions/)、[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)、[Nsight Systems 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，用于编写可复现命令。
- 同学讨论：本会话没有提供任何讨论记录；如实际有讨论，请使用者补充姓名与讨论内容。

## 提交前由本人确认

请使用者检查以上说明是否完整、确认符合课程要求，并补充签名、学号和日期。此处不代替本人签署承诺。

姓名：__________  学号：__________  签名：__________  日期：__________
