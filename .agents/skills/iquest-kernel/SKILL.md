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
- 要评测机上**实测**的数（带宽上限、launch / D2H 开销、warp load 连续性、block 大小与 barrier、逐元素函数代价、读两遍的代价、L2 冷热）时读 [H20 评测机实测](references/h20-probe.md)。
- 规则原文：[赛制与初赛规则](references/rules/rules.md)、[FAQ 1–78 逐条](references/rules/faq-1-78-2026-11-27.md)（没有网络时读这两页；要点和队内实测补充在 [赛制与 FAQ](references/competition.md)）。
- 选优化手段时先过一遍 [评测机实测的技巧清单](references/tricks.md)（访存 / 固定开销与收尾 / 计算三类，每条带平台实测数字）。
- 从 SASS 症状找做法（launch 间隙、load 下沉、spill、掩码、gather、FP8 量化、原子累加），以及哪些指令在 SM90 或默认编译目标下不可用，读 [SM90 机制速查](references/sm90-mechanisms.md)。

正式题以外的算子（模拟赛题库、通用做法）按类别读：

| 类别 / 搜索词 | 参考页 |
| --- | --- |
| 题库里有哪些题、接口、容差、用例尺寸、主机指针陷阱 | [题库速查](references/general/problem-bank.md) |
| 激活函数 / 逐元素 / elementwise / 带宽平台 | [逐元素映射](references/general/elementwise.md) |
| norm / loss / argmax / softmax / 按维归约 / 两阶段融合 | [归约、归一化与前缀](references/general/reduction.md) |
| 卷积 / 池化 / 模板 / edge detect / box blur | [模板、卷积与池化](references/general/stencil-conv-pool.md) |
| 矩阵乘 / GEMM + 激活 / 精度选择 / 量化 GEMM | [稠密矩阵乘](references/general/gemm.md) |
| 小用例 / launch 开销 / 评测口径 / 无 NCU 的测量 / Run 探针 | [小用例的固定开销与测量方法](references/general/fixed-overhead.md) |

每页第一行的注释是它的分类：参考页是 `kind`（用途）和 `trust`（可信度），技巧页另有 `bound`（针对的瓶颈：overhead / memory / compute）、`role`、`needs`（前提）和 `h20`（评测机探针的结论）。可信度从高到低是 `rule` > `h20-measured` > `mixed` > `spec` / `extracted` > `upstream-measured`；**上游页面与评测机实测冲突时，以实测为准**。全部页面按可信度和用途排的总表在 [知识目录](references/catalog.md)。先按 [H20 评测机实测](references/h20-probe.md) 的「按瓶颈类型取舍」判断当前解属于哪种瓶颈，再只读针对该瓶颈的页面。

已经有 SASS 或寄存器读数、要找具体写法时，读 [技巧页索引](references/techniques/index.md)：约一百个单页技巧，每页是症状、可照抄的写法、SASS 判据、上游数字和陷阱。先看索引里的「profile 症状」和「上游证据」两列，再只读对得上的页。

需要已有实现、PR 改动或测量记录时，跟随算子页末尾的「优化案例」。先比对上游的 shape、精度、硬件和软件版本，再选一条适合当前瓶颈的做法。

选出一个与实际 shape 相符的起点，再针对浪费最大的访存、launch 或低并行度做改动。用完整正确性要求和逐用例耗时验证，核对引入的上游代码许可、目标架构和 API 版本。把上游实测配置与 H20 待测配置分别标明。
