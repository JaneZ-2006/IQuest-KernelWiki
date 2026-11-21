---
name: iquest-kernel
description: 为 IQuest Kernel Competition 查找 NVIDIA H20 上的 CUDA C++、Triton、CuTe DSL 算子优化方案和上游实现。Use for SwiGLU backward, sink attention, batch-invariant GQA, ISA indexer, and FP8 MoE on SM90.
---

# IQuest Kernel

先从比赛题面和 harness 获取算子语义、shape、dtype、stride、误差要求和提交接口。按题名只读相关页面，需要判断资源或计时口径时再打开对应参考。

| 题名 / 搜索词 | 参考页 |
| --- | --- |
| SwiGLU backward / SiLU gradient / fused pointwise | [SwiGLU backward](references/swiglu-backward.md) |
| Sink attention / learnable sink / online softmax | [Sink attention](references/sink-attention.md) |
| Batch-invariant GQA / fixed split-KV / deterministic attention | [Batch-invariant GQA](references/batch-invariant-gqa.md) |
| ISA indexer / sparse attention / score / top-k | [ISA indexer](references/isa-indexer.md) |
| FP8 MoE / routing / quantization / grouped GEMM | [FP8 MoE](references/fp8-moe.md) |

- 查显存带宽、L2、occupancy、SM90 和 TMA/WGMMA 时读 [H20 规格](references/h20.md)。
- 查计时、得分、工具链与提交限制时读 [初赛规则与 FAQ 摘要](references/competition.md)。
- 从 SASS 症状找做法（launch 间隙、load 下沉、spill、掩码、gather、FP8 量化、原子累加），以及哪些指令在 SM90 或默认编译目标下不可用，读 [SM90 机制速查](references/sm90-mechanisms.md)。

需要已有实现、PR 改动或测量记录时，跟随算子页末尾的「优化案例」。先比对上游的 shape、精度、硬件和软件版本，再选一条适合当前瓶颈的做法。

选出一个与实际 shape 相符的起点，再针对浪费最大的访存、launch 或低并行度做改动。用完整正确性要求和逐用例耗时验证，核对引入的上游代码许可、目标架构和 API 版本。把上游实测配置与 H20 待测配置分别标明。
