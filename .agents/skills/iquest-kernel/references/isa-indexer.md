<!-- kind: operator-guide; trust: upstream-measured; scope: 正式题 isa-indexer 的优化起点 -->
# ISA indexer

关键词 `indexer` `sparse attention` `score tile` `top-k` `bitonic` `radix select` `tie break`

## 先确认题面

从题面取打分公式、有效 key 范围、是否给定候选集、选择粒度、索引坐标、并列规则、输出顺序及填充值。DeepSeek Lightning Indexer 是公开的 score + select 参考，其公式、数据类型和索引语义以该实现为例，比赛定义见正式题面。 [DeepSeek-V3.2 技术报告](https://arxiv.org/abs/2512.02556)

| 情况 | 优先尝试 | H20 上的取舍 |
| --- | --- | --- |
| 成块的 query/key 点积 | 一次加载 key tile 供多个 query/head 复用。按题面在寄存器完成 score 后处理和 heads 归约 | Tensor Core 路径取决于 dtype 及允许误差，核对 head 归约前后的非线性位置 |
| mask、变长序列或候选列表 | 按逻辑有效区间发 tile，只对边界加 mask。对稀疏候选尽量合并同页/相邻 key | 先省掉计算和 logits 流量，再比较 gather 是否破坏连续访问 |
| 小 K 或可驻留的小行 | 在 warp/CTA 内用 compare-exchange，pair 携带 score 和 index，比较只保留 K 个候选 | 测量寄存器、分支与 shuffle。需要稳定 tie 时在比较器中实现 |
| 很长行，完整 logits 写回成本较大 | 融合 score tile 与局部 Top-k，输出各 tile 的候选，再用相同顺序规则做全局合并 | 只有局部 K 候选后可无损全局选择。K 接近 tile 大小时比较两阶段 radix select |
| 大 K，候选集很长 | 基于有序 key 编码做 radix histogram，定位阈值后收集严格优于阈值和所需的等值项 | 计入 histogram 和清零开销。需要排序时再排序选中的 K 个候选 |

## 排序约束与边界

自行实现 compare-exchange、radix selection 或分层 merge。禁用 API 见 [初赛规则](competition.md)。同一套 score/index 比较器贯穿局部与全局选择，按题面处理 NaN、正负零和并列。mask 的无效 key 始终排在有效项之后，特别检查有效数不足 K、非 2 的幂、最大位置和局部并列跨 tile。

## 上游实现

- CUDA C++ · 从 DeepGEMM 的 `sm90_fp8_paged_mqa_logits` 查分块打分。DeepSelect 用于研究 Top-k 分层选择，按题面自己实现选择部分。 [DeepGEMM attention API](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/apis/attention.hpp) · [DeepSelect](https://github.com/deepseek-ai/DeepSelect)
- Triton · 参考 fused attention 的 score tile 与 mask。局部选择用基本的比较、交换和 gather 实现，全局 merge 可单独 launch。 [Triton Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
- CuTe DSL · 从 Hopper FMHA 只取 QK 的 tile、copy 和 accumulator layout；按题面实现 score 归约、候选选择和输出 gather。 [CUTLASS Hopper FMHA](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/python/CuTeDSL/hopper/fmha.py)

## 优化案例

按改动、上游实现和 H20 试法查阅 [优化案例](cases/isa-indexer.md)。

## 机制线索

指令级的症状与做法（含在 SM90 上不可用的项）见 [SM90 机制速查](sm90-mechanisms.md#isa-indexer)。
