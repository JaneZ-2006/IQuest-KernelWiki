<!-- kind: case-study; trust: upstream-measured; scope: 正式题 isa-indexer 的上游实现与 PR 案例 -->
# ISA indexer 优化案例

这些工作研究 learned sparse attention 的打分、布局与选择阶段。用正式题面核对 ISA 的打分公式、dtype、mask、索引坐标及 tie-break。

## DeepGEMM 与 vLLM DSA 的 SM90 打分基线

- **改动** vLLM 将 indexer K cache 与主 attention 的 K cache 分开，按请求有效区间算 MQA logits，再进行 row-wise Top-k。DeepGEMM 的 `sm90_fp8_paged_mqa_logits` 提供 SM90 分页打分实例。 [vLLM 技术博客](https://vllm-project.github.io/2025/09/29/deepseek-v3-2.html) · [DeepGEMM attention API](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/apis/attention.hpp)
- **H20 试法** 先做无全局 padding 的分块打分基线。短 query 比较不同 query/head packing，长且不均匀的行按有效长度分配 tiles。量化和 page table 只在题面有相应布局时加入。

## HyScale / FlashTopK 的融合 score + select

- **改动** 按采样阈值过滤 score，融合打分和入选候选写回。候选不足或超过容量的行有 exact 处理路径，避免近似阈值改变最终 Top-k。仓库列出 SM90 H20、FP8/BF16、32 heads × 128 及 K≤4096 的支持，依赖 CuTe DSL 4.5+，高于比赛镜像的 4.3.5，移植思路而非直接复用代码。论文的训练性能数字来自其多 GPU 实验。 [HyScale 论文](https://arxiv.org/abs/2610.32057) · [FlashTopK 源码与支持范围](https://github.com/Tencent-Hunyuan/FlashTopK)
- **H20 试法** 先测逐 tile exact local Top-k 加 final merge，比较省下的完整 logits 与候选流量 `num_tiles * K * (score_bytes + index_bytes)`。如果 K 接近 tile 长度，再评估阈值筛选及慢路径占比。始终保持题目要求的全局 tie-break。

## RadiK 与 DeepSelect 的 radix selection

- **改动** RadiK 逐轮做 radix histogram，缩小还需检查的候选集。DeepSelect 提供面向 DSA 及采样的实现，可读取选择与输出收集代码。 [RadiK 论文](https://arxiv.org/html/2501.14336v1) · [DeepSelect 源码](https://github.com/deepseek-ai/DeepSelect)
- **H20 试法** 超长行、大 K 时比较基于阈值的自实现选择与局部 bitonic 加 merge。测偏斜分布、所有分数相同、有效项不足 K 和重复阈值。最后只排序题面要求有序的选中项，遵守初赛自行实现 Top-k 的限制。

## SGLang #49102 的 BF16 logits 和分块调度

- **改动** CUDA prefill indexer 增加 BF16 logits 写回和接受 BF16 score 的 ragged Top-k。相同 logits 显存预算可容纳约两倍行数。PR 的实现演化也展示了通过 row schedule 平衡不同 key 范围。查 `dsa/utils.py` 和 `topk_v2.cuh`。 [SGLang PR #49102](https://github.com/sgl-project/sglang/pull/49102/files)
- **H20 试法** 先保持 FP32 logits，单独试按行长均衡调度。若题面允许 BF16 score，再对比一次写读缩减和第 K 名附近的次序变化。将 cast 前后索引比对与数值容差分开测量。

## TensorRT-LLM #11899 融合 indexer K 预处理

- **改动** 将两段 BF16 输入拼接、逐行取 amax 定 scale 与 E4M3 量化融合成一个 CUDA kernel，同时产生 per-row scale。每行一个 warp，每 CTA 8 行，BF16 用 8 字节向量读，FP8 用 4 字节写。该 PR 不含 Walsh–Hadamard 变换。查 `fusedCatFp8.cu`。 [TensorRT-LLM PR #11899](https://github.com/NVIDIA/TensorRT-LLM/pull/11899/files) · [KernelWiki 线索](https://github.com/mit-han-lab/KernelWiki/blob/master/sources/prs/TensorRT-LLM/PR-11899.md)
- **H20 试法** 如题面确实含类似的拼接或预变换，比较写回完整中间张量与寄存器内处理后直接量化。打分已拿到量化 Q/K 时直接复用其布局，省去重复预处理。
