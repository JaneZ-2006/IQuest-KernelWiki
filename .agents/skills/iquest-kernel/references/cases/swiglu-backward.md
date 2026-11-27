<!-- kind: case-study; trust: upstream-measured; scope: 正式题 swiglu-backward 的上游实现与 PR 案例 -->
# SwiGLU backward 优化案例

## Liger Triton 合并两路梯度

- **改动** 一次读 gate、up 和上游梯度，复用 sigmoid 和 SiLU，直接产生两路梯度。查 `_swiglu_backward_kernel` 的行映射、mask 和 cast 位置。论文 §3.3 讨论算子融合，上游实现用输入缓冲区保存梯度。 [Liger 论文](https://arxiv.org/html/2410.10989v1) · [Triton 源码](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py)
- **H20 试法** 连续输入用扁平 tile，行间有 padding 时沿 stride-1 分 tile。对短行尝试每 CTA 多行，对长行比较整行与分列，基于 `5 * numel * sizeof(dtype)` 对照有效带宽。按题面保持输入与输出的别名约定。Liger 论文中的训练吞吐包含多种融合算子。

## Liger #1277 的 CuTe DSL predication 与向量搬运

- **改动** CuTe DSL 实现提供带尾部 predication 的通用 backward，以及每线程每张量 128-bit copy 的专门路径。后者与 packed-FP32 计算一起由 Blackwell 条件选中。查 `_swiglu_bwd_kernel`、`_swiglu_bwd_vec_kernel` 和 `_dispatch_plan`。 [Liger PR #1277](https://github.com/linkedin/Liger-Kernel/pull/1277/files) · [CUTLASS 4.3.5 elementwise copy](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/python/CuTeDSL/ampere/elementwise_apply.py)
- **H20 试法** 用标量 FP32 数学测试 128-bit copy 的独立收益。对齐判断覆盖三路输入和两路输出及实际 stride。对照 16 B 主路径与奇数尺寸尾块，留意增加每线程元素数后 exp 吞吐及寄存器变化。

## Megatron fused bias/SwiGLU 的计算与存储取舍

- **改动** `bias_swiglu_back` 重算带 bias 的激活和导数。包装层可选择将激活以 FP8 保存、在 backward 恢复为原 dtype，节省的是 forward→backward 的激活容量。查 `swiglu_back` 与 `BiasSwiGLUFunction`。 [Megatron-LM 源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/fusions/fused_bias_swiglu.py)
- **H20 试法** 若接口给出原始 gate/up，就比较 kernel 内重算 sigmoid 与读取题面已有中间值的流量和误差。bias 梯度、训练保存张量与 FP8 压缩仅用于接口明确要求的变体。

## vLLM #41986 的中间舍入回归

- **改动** FP8 MoE 的 forward case。PR 先把乘法提升到 FP32，再调整回与 CUDA `silu_and_mul` 一致的顺序。对照 `_silu_mul_per_token_group_quant_fp8_colmajor`，关注 clamp、激活 cast、乘法 cast 和量化前累加。 [vLLM PR #41986](https://github.com/vllm-project/vllm/pull/41986/files) · [KernelWiki 线索](https://github.com/mit-han-lab/KernelWiki/blob/master/sources/prs/vllm/PR-41986.md)
- **H20 试法** backward 先逐步匹配正式参考的舍入点，再分别尝试 FMA 合并或近似数学。对照 BF16/FP16 边界、clip 边界、大绝对值与接近零的输入。
