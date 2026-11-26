<!-- kind: case-study; trust: upstream-measured; scope: 正式题 sink-attention 的上游实现与 PR 案例 -->
# Sink attention 优化案例

## GPT-OSS Triton 将 sink 放在 softmax 收尾

- **改动** `_attn_fwd` 在已有 FlashAttention 在线状态上加每 head 的 sink。收尾时只更新归一化分母。正常 K/V tile 仍使用原有矩阵计算和 window mask。 [GPT-OSS 模型卡](https://arxiv.org/abs/2508.10925) · [GPT-OSS Triton 源码](https://github.com/openai/gpt-oss/blob/main/gpt_oss/triton/attention.py)
- **H20 试法** 把 sink 当作零 value 的单个贡献。直接路径比较初始化状态与最终合并。尾部合并用共同最大值稳定缩放，检查 sink 大幅超过实 token 和空 KV。split-KV 则让统一输出阶段只计入一次 sink。

## vLLM FA3 与 Triton 的两种 sink 路径

- **改动** FA3 性能 PR #22478 更新 vLLM FlashAttention fork 的固定版本。Triton 的 unified attention 另有直接和分段实现，可查 `USE_SINKS`、`NUM_SEGMENTS_PER_SEQ` 与 partial 合并。 [vLLM PR #22478](https://github.com/vllm-project/vllm/pull/22478) · [Triton unified attention 源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)
- **H20 试法** 先实现可与正式结果对比的一 CTA 路径。Q 较短且 CTA 数不足时，比较在第一个 split 加 sink 与全局 merge 加 sink。首段为空时仍需正确计入 sink。PR #22478 可定位 FA3 版本，Triton 源码则可直接定位分段算法。

## FlashAttention-3 的 Hopper 流水

- **改动** 论文将 TMA 搬运、WGMMA 和 softmax 工作交错，并用 warp specialization 隐藏延迟。论文的 attention 性能结果来自 H100。 [FlashAttention-3 论文](https://arxiv.org/abs/2407.08608) · [Hopper 主循环](https://github.com/Dao-AILab/flash-attention/tree/main/hopper)
- **H20 试法** 对 prefill 分离完全有效与边界 tile。已有 sink 正确性基线后，分别测试 tile、pipeline 深度和 warp 分工。FP8 与低精度 softmax 的转换需按题面精度条件独立验证。

## CuTe DSL 的 sink backward 与空行

- **改动** FlashAttention #2706 为 SM90 等架构增加 learnable sink backward，使用输出归约与 LSE 推出 sink 梯度，并增加 sink-only 行处理。查 `flash_bwd_postprocess.py`。FlashInfer #9693 展示 persistent decode 中空 KV 任务仍需遵循最后的 barrier 顺序。两个 PR 在 2026-11-21 核对时均为 open，代码可能继续变动。 [FlashAttention PR #2706](https://github.com/Dao-AILab/flash-attention/pull/2706/files) · [FlashInfer PR #9693](https://github.com/flashinfer-ai/flashinfer/pull/9693/files)
- **H20 试法** forward 用空行检查输出、LSE 和各 warp 同步。如果题目要求 backward，从全局 LSE 计算 sink 概率并核对每 head 梯度的归约轴。CuTe DSL 对照比赛版本 4.3.5 的可用 API。
