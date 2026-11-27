<!-- kind: case-study; trust: upstream-measured; scope: 正式题 batch-invariant-gqa 的上游实现与 PR 案例 -->
# Batch-invariant GQA 优化案例

## FlashInfer #1675 固定 split-KV 与归并

- **改动** `fixed_split_size` 让每个请求按固定 KV 页数切分，避免批次调度改变分段长度，`merge_states` 以固定顺序归并。固定切分仍会因请求长度改变 CTA 数。参照论文中的分块 softmax 与运行时调度。 [FlashInfer PR #1675](https://github.com/flashinfer-ai/flashinfer/pull/1675/files) · [Attention API](https://docs.flashinfer.ai/api/attention.html) · [FlashInfer 论文](https://arxiv.org/abs/2501.01005)
- **H20 试法** 在页数与 token 数之间明确换算。用基于逻辑 KV 位置的固定分段处理长 KV、短 Q。记录 partial 的 bytes、有效 CTA 数和 merge 时间。用不同 batch 邻居及页表布局比较正式要求的 exactness。

## SGLang #10645 对齐 prefill、decode 与 KV cache

- **改动** SGLang 的 FlashInfer 接入固定 prefill/decode split，并在 CUDA Graph 路径禁用 split。技术博客还记录了对 chunked prefill 边界做对齐的必要性。不同引擎模式选择可受调度限制，具体一致性范围要由测试定义。 [SGLang PR #10645](https://github.com/sgl-project/sglang/pull/10645/files) · [SGLang 技术博客](https://lmsys.org/blog/2025-09-22-sglang-deterministic/)
- **H20 试法** 若题目跨 prefill/decode 比较，统一逻辑 KV 流，包括从 cache 与当前输入读到的 token。固定 per-query 算术顺序。用一个请求先单独运行，再与其他请求合批、换 slot，追加 split 边界前后长度的用例。

## Thinking Machines 对固定切分的解释

- **机制** 只按运行时设备负载选择 split 会改变浮点归约树。可以固定每段逻辑长度，再对独立 query、head 或 split 改变 GPU 上的任务分配。批处理一致性、重复运行一致性与跨阶段一致性分别需要对应测试。 [Thinking Machines Lab 技术博客](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [vLLM Batch Invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/)
- **H20 试法** 从不切 KV 的参考路径开始。并行不足时固定合并树，再比较不同 CTA 映射。若两个候选的 split 或 tile 改变舍入，按题意重新验证 bitwise 或 tolerance。

## FlashAttention #2145 和 #2360 的 SM90 dataflow

- **改动** #2145 让 SM90 pack-GQA 处理可广播的 mask。#2360 增加 paged KV 的 TMA 与 `cp.async` 路径。两项可独立用于 KV 复用和页内搬运。 [FlashAttention PR #2145](https://github.com/Dao-AILab/flash-attention/pull/2145/files) · [FlashAttention PR #2360](https://github.com/Dao-AILab/flash-attention/pull/2360/files) · [KernelWiki PR 索引](https://github.com/mit-han-lab/KernelWiki/blob/master/queries/by-repo.md#dao-ailabflash-attention)
- **H20 试法** 把共享 KV 的 Q heads 放在同一 tile，检查 head-dependent mask 对应逻辑 Q head。对齐且页内连续时试 TMA。用标量或 `cp.async` 处理不规则边界时保持相同的 MMA 与归约顺序。
