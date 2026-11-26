<!-- kind: case-study; trust: upstream-measured; scope: 正式题 fp8-moe 的上游实现与 PR 案例 -->
# FP8 MoE 优化案例

## vLLM #16753 和 SGLang #5196 的 H20 分组 GEMM 配置

- **改动** 两个框架为 DeepSeek V3/R1 加入 H20 的 `fp8_w8a8` 配置。vLLM 的示例键含 `E=256,N=128,block_shape=[128,128]`。其中 M=1 的 tile 是 `16×64×128`，4 warps、3 stages。不同 M 的 N/K tile 与分组配置会变化。 [vLLM PR #16753](https://github.com/vllm-project/vllm/pull/16753/files) · [SGLang PR #5196](https://github.com/sgl-project/sglang/pull/5196/files)
- **H20 试法** 将相近的 M、N、K、活跃 expert 数和量化分块作为初始点。分别记录 gate/up 和 down 投影的 tile 覆盖率、padding 与 CTA 数量。对不同路由分布重新测量。

## SGLang #47070 的 H20 96 GB Triton 调参

- **改动** Qwen3-30B-A3B 的 `E=128,N=768`、128×128 block FP8。PR 报告在 8×H20 96 GB 用 Triton 3.8.0 调了 18 个 batch size。相对 Triton 3.3.1 配置的 kernel 时间改善中位数 2.2%，最大 28.3% 对应 M=256。新配置在 M=1 使用 `16×64×128`，4 warps、3 stages。 [SGLang PR #47070](https://github.com/sgl-project/sglang/pull/47070/files)
- **H20 试法** 先比较 `BLOCK_N=64/128`，再按寄存器和 shared memory 扫 stages。以比赛 Triton 版本、单 GPU 与实际 expert 负载测量。vLLM #54668 的窄 N tile 是 H20-3e 的相近例子，可作为候选配置。 [vLLM PR #54668](https://github.com/vllm-project/vllm/pull/54668/files)

## DeepGEMM 的 SM90 路由布局与 scale

- **改动** M-grouped contiguous 接口将同一 expert 的 token 连续放置并按其 M tile 对齐，masked 接口支持各 expert 有独立有效行数。scale 格式文档列出 SM90/SM100 布局差异。 [DeepGEMM 源码](https://github.com/deepseek-ai/DeepGEMM) · [Scale 格式](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md)
- **H20 试法** token 较多时比较 expert-major packing 与每 route 直接 gather。保持 routing 信息可回溯。对齐可以减少计算分支，但要计入 padding 和写回。对两段 GEMM 分别固定 scale 轴、block 大小与 cast。

## vLLM #41986 的 SwiGLU 与 FP8 重量化

- **改动** DeepGEMM FP8 路径将 clamp 传到 fused SiLU/mul/quant。较早 patch 无条件提高乘法精度，引入约 1 FP8 ULP 的差异。最终按 CUDA `silu_and_mul` 的中间 cast 顺序对齐，再做量化。 [vLLM PR #41986](https://github.com/vllm-project/vllm/pull/41986/files) · [KernelWiki 线索](https://github.com/mit-han-lab/KernelWiki/blob/master/sources/prs/vllm/PR-41986.md)
- **H20 试法** 首先匹配分步基线的 clamp 和中间 dtype，再把 activation、group amax 与量化合到一起。对于 near-clamp、all-zero block 和通道尾块，分别比较 scale、FP8 值与最终输出。

## MonoMoE 的小 batch weight-major persistent 调度

- **改动** CUDA 实现将整个小 token tile 映射到 Tensor Core 的 N 维，按 expert weight 切 CTA。persistent grid 合并路由、两段投影、激活和 combine。H200 E4M3/128×128 权重 scale 实验里，完整 routed-MoE 对 vLLM Triton Grouped GEMM 的最高加速为 1.54×。 [MonoMoE 论文 §3–4](https://arxiv.org/html/2609.04244v1) · [FlashInfer 实现](https://github.com/flashinfer-ai/flashinfer/tree/main/csrc/fused_moe/monomoe)
- **H20 试法** 少 token、expert 分布稀疏时先测 weight-major tile 是否增加独立 CTA 和带宽，再判断跨阶段融合是否值得。按 H20 可见 SM 数重算 launch 和占用，H200 数字用于理解原实验。

## HPC-Ops 与推理框架的阶段测量

- **改动** vLLM 与 SGLang 集成文章分别介绍 Hopper MoE 后端与定制 GEMM 后端如何按模型配置选择。HPC-Ops fused MoE benchmark 提供端到端和专家阶段的复现入口。 [vLLM 技术博客](https://vllm.ai/blog/2026-07-06-vllm-hpc-ops) · [SGLang 技术博客](https://www.lmsys.org/blog/2026-08-07-hpc-ops-sglang/) · [HPC-Ops benchmark](https://github.com/Tencent/hpc-ops/blob/main/benchmark/fused_moe/README.md)
- **H20 试法** 用逐阶段耗时判断应优化 packing、两段 GEMM 或 combine，再按提交入口测完整耗时。上游框架 dispatch、CUDA Graph 或多 GPU 报告仅在对应口径下比较。
