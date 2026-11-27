<!-- kind: operator-guide; trust: upstream-measured; scope: 正式题 batch-invariant-gqa 的优化起点 -->
# Batch-invariant GQA

关键词 `grouped-query attention` `bitwise` `determinism` `fixed split size` `split-KV` `paged KV`

## 固定每个请求的归约顺序

从题面确认 invariance 比较的是 batch 组成、排列、padding，还是也涵盖 prefill/decode 或 KV 分页变化，以及比较口径是否要求 bitwise。设计时固定每个逻辑 query/head 的 key 遍历、tile 边界、局部累加、split 合并顺序和精度模式。允许改变 CTA 调度次序，前提是每个输出的运算树保持一致。 [Thinking Machines Lab](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

| 形状或症状 | 优先尝试 | 需要保持的条件 |
| --- | --- | --- |
| query/head CTA 足够 | 一 CTA 处理一组共享 KV 的 Q heads 或 query tile，顺序扫 key | 物理 batch 大小和 slot 位置只改变地址或任务映射 |
| decode 小 batch、长 KV、SM 未填满 | 固定逻辑 split 长度，并让一个 CTA 以固定 split 索引顺序或固定树合并 partial | 禁止依赖 batch 总量、完成顺序或 SM 数改变 split；用 request-local 位置确定边界 |
| KV 重读多 | 一个 tile 复用 KV 给同一组 Q heads，按题面映射 kv head | tail head predication 与 Q 布局在不同 batch 下保持精度路径一致 |
| 页表不规则 | 按逻辑 key 位置遍历，页表只负责物理地址转换 | 保留 split 边界及累加顺序，周期与布局有关的路径须验证 |

在 batch size 1、扩充其他请求、重排 slot、不同 padding、split 边界附近长度下比较同一请求。split 合并可复用 [online softmax 状态](sink-attention.md#语义与合并)。测 H20 上固定 split 的 partial 写回和合并开销。

## 上游实现

- CUDA C++ · FlashInfer 的 deterministic attention 以固定 split size 为选项，FlashAttention #2360 提供 SM90 paged 搬运实例。 [SGLang deterministic 实现说明](https://github.com/lm-sys/lm-sys.github.io/blob/main/blog/2025-09-22-sglang-deterministic.md) · [FlashAttention #2360](https://github.com/Dao-AILab/flash-attention/pull/2360)
- Triton · 从 SGLang Triton backend 查 deterministic 路径和固定 decode split，保持 key tile 与归约参数独立于 batch 组成。 [SGLang Triton backend](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/triton_backend.py)
- CuTe DSL · Hopper FMHA 提供基本布局与片内流水。参考 FlashAttention #2145 查看 SM90 pack-GQA 对 mask 广播的处理，另按题面固定归约树。 [CUTLASS Hopper FMHA](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/python/CuTeDSL/hopper/fmha.py) · [FlashAttention #2145](https://github.com/Dao-AILab/flash-attention/pull/2145)

## 优化案例

按改动、上游实现和 H20 试法查阅 [优化案例](cases/batch-invariant-gqa.md)。

## 机制线索

指令级的症状与做法（含在 SM90 上不可用的项）见 [SM90 机制速查](sm90-mechanisms.md#sink-attention-与-batch-invariant-gqa)。
