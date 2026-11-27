---
name: iquest-kernel
description: 为 IQuest Kernel Competition 查找 NVIDIA H20 上的 CUDA C++、Triton、CuTe DSL 算子优化方案和上游实现。Use for SwiGLU backward, sink attention, batch-invariant GQA, ISA indexer, and FP8 MoE on SM90.
---

# IQuest Kernel

处理正式比赛任务时，先读 [赛制与 FAQ](references/competition.md)，再从正式题面和 harness 获取算子语义、shape、dtype、stride、误差要求和提交接口。写实现前核对允许的语言、依赖、指令和跨调用复用范围。按官方计时口径做基准测试。只有候选版本通过正确性验证，且在比赛时可用的 H20 上同口径实测快于当前基线，才进行正式 Submit。

| 题名 / 搜索词 | 参考页 |
| --- | --- |
| SwiGLU backward / SiLU gradient / fused pointwise | [SwiGLU backward](references/swiglu-backward.md) |
| Sink attention / learnable sink / online softmax | [Sink attention](references/sink-attention.md) |
| Batch-invariant GQA / fixed split-KV / deterministic attention | [Batch-invariant GQA](references/batch-invariant-gqa.md) |
| ISA indexer / sparse attention / score / top-k | [ISA indexer](references/isa-indexer.md) |
| FP8 MoE / routing / quantization / grouped GEMM | [FP8 MoE](references/fp8-moe.md) |

- 查显存带宽、L2、occupancy、SM90 和 TMA/WGMMA 时读 [H20 规格](references/h20.md)。

需要已有实现、PR 改动或测量记录时，跟随算子页末尾的「优化案例」。先比对上游的 shape、精度、硬件和软件版本，再选一条适合当前瓶颈的做法。

选出一个与实际 shape 相符的起点，再针对浪费最大的访存、launch 或低并行度做改动。用完整正确性要求和逐用例耗时验证，核对引入的上游代码许可、目标架构和 API 版本。把上游实测配置与 H20 待测配置分别标明。
