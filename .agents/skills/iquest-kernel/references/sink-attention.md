<!-- kind: operator-guide; trust: upstream-measured; scope: 正式题 sink-attention 的优化起点 -->
# Sink attention

关键词 `learnable sink` `virtual token` `SDPA` `online softmax` `GQA` `causal`

## 语义与合并

GPT-OSS 的公开变体给每个 Q head 一个额外 sink logit，虚拟 token 对 value 加权和的贡献为零。先核对比赛的 sink 形状、scale、mask、允许的 KV 长度和输出。在这个变体中，可把 sink 初始化为在线 softmax 状态 `(m,l,o) = (sink,1,0)`，也可在归约结束后只合并一次。 [GPT-OSS Triton attention](https://github.com/openai/gpt-oss/blob/main/gpt_oss/triton/attention.py)

- KV tile 维持 `m=max(score)`、`l=sum(exp(score-m))`、`o=sum(exp(score-m)*V)`。合并两个状态时 `m_new=max(m_a,m_b)`，将两边的 `l/o` 分别乘 `exp(m_i-m_new)` 后相加，最后 `o/l`。用 `exp2` 时让 score、sink 和 LSE 使用一致尺度。空 tile 可跳过，避免 `-inf - (-inf)`。
- split-KV 只在全局合并环节加一次 sink。若 partial 存的是段内已归一化输出，应先恢复段内分子或用段内 LSE 计算归并权重。
- Prefill 先按 Q tile 分块，跳过完全被 mask 的 KV tile，仅对边界 tile 逐元素加 mask。Decode 的 Q 很短、独立任务少时比较 split-KV 与直接路径，把额外工作区和 launch 计入时间。
- 校验 sink 主导、sink 远小于最大实际 logit、可见 KV 为空、奇数长度、causal/window 边界及各 Q head 对应的 sink。

## 上游实现

- CUDA C++ · 从 FlashAttention-3 Hopper 主循环复用 QK/PV 流水，再把 sink 加入 softmax 更新。 [FlashAttention Hopper](https://github.com/Dao-AILab/flash-attention/tree/main/hopper)
- Triton · GPT-OSS 已有 learned sink，Triton 教程可单查 online softmax 与 causal tile 划分。 [GPT-OSS attention](https://github.com/openai/gpt-oss/blob/main/gpt_oss/triton/attention.py) · [Triton Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
- CuTe DSL · Hopper FMHA 示例适合查看 copy/MMA pipeline，sink 更新移植到 softmax 状态或最终合并。 [CUTLASS Hopper FMHA](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/python/CuTeDSL/hopper/fmha.py)

## 优化案例

按改动、上游实现和 H20 试法查阅 [优化案例](cases/sink-attention.md)。

## 机制线索

指令级的症状与做法（含在 SM90 上不可用的项）见 [SM90 机制速查](sm90-mechanisms.md#sink-attention-与-batch-invariant-gqa)。
