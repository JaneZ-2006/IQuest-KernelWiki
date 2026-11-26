<!-- kind: operator-guide; trust: upstream-measured; scope: 正式题 fp8-moe 的优化起点 -->
# FP8 MoE

关键词 `routed experts` `grouped GEMM` `WGMMA` `FP8 E4M3` `block scale` `silu_and_mul` `scatter` `combine`

## 按题面选融合边界

先确认入口包含哪些阶段，router 是否已给 expert IDs/weights，权重与激活的 FP8 格式和 scale 粒度，gate/up/down 布局，shared expert 是否参与，最终 combine 的 dtype 和累加顺序。常见实现可以拆成路由与打包、第一阶段 grouped GEMM、activation 与重新量化、第二阶段 grouped GEMM、combine。对照正式题面决定实际边界。

| 形状或症状 | 优先尝试 | 测量与边界 |
| --- | --- | --- |
| decode 小 token，活跃 expert 稀疏 | 只发有工作量的 expert tile。调小 M tile，优先保持权重读合并。测按 route 直接读取与先打包 | 活跃 CTA 数、M padding 比例、权重带宽、额外 launch |
| token 多且 expert 不均匀 | 按 expert 计数和 prefix offset 压紧 routes，按每个 expert 的 tile 数分派；比较 persistent scheduler | 保留 token/route 映射。避免单个大 expert 垄断尾部波次 |
| Q/DQ 或 activation 中间张量占带宽 | 在合法的 epilogue 合并 bias/activation，融合取 amax、scale 与 FP8 写出时检查 reduction 粒度 | 核对 scale layout、clip、rounding、all-zero block 和 tail |
| combine 原子累加热或顺序敏感 | 写每条 route 的 partial，再按 token 固定 route 次序累加，输出时 cast | 取舍 partial 流量与 atomic 争用，按题面检查可重复性 |
| 路由要求 Top-k | 用 [ISA indexer 的选择策略](isa-indexer.md) 实现合法选择。若输入已有 indices，直接用它们构造 expert 工作量 | 并列、空 expert、偏置与归一化位置按题面核对 |

## SM90 FP8 细节

- scale 与 K 维块相关时，在正确的 K 区间累加和缩放。单个最终 scale 只可用于共同 scale 的贡献。scale 的编码、方向及转置依据本题定义。 [DeepGEMM scale 格式](https://github.com/deepseek-ai/DeepGEMM/blob/main/docs/scaling-factor-format.md)
- 用 `2*M*N*K` 计 GEMM FLOP，以实际路由、scale、packing、两次 GEMM 的中间值和 combine 估算整体开销。参考 [H20 规格](h20.md)。CUDA 和 CuTe DSL 查 SM90 的 WGMMA，Triton 检查 `tl.dot` 的 FP8 lowering 与累加模式。
- 实测按 token 数、活跃 expert 数、负载偏斜、K 尾部和 scale 分块边界划分。先用独立阶段定位时间，再对提交入口整体计时。

## 上游实现

- CUDA C++ · DeepGEMM 的 SM90 FP8 grouped GEMM 展示 scale 与输入布局，CUTLASS Hopper grouped GEMM 展示跨 expert 的 tile 调度。 [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) · [CUTLASS Hopper Grouped GEMM](https://github.com/NVIDIA/cutlass/tree/main/examples/57_hopper_grouped_gemm)
- Triton · vLLM 的 TritonExperts 适合查看 route padding、两段 GEMM 和 SwiGLU/量化融合。按比赛接口实现所需阶段。 [vLLM Triton MoE](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/experts/triton_moe.py)
- CuTe DSL · 从 Hopper grouped GEMM 读 expert tile 映射，从 Hopper dense FP8 样例读 SM90 MMA/epilogue。两个 Hopper 样例来自上游 main。移植时按比赛镜像 4.3.5 核对 API，并保持题面的 scale 粒度。 [Hopper Grouped GEMM](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/hopper/kernel/grouped_gemm/grouped_gemm.py) · [Hopper Dense FP8 GEMM](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py) · [CUTLASS 4.3.5](https://github.com/NVIDIA/cutlass/tree/v4.3.5/examples/python/CuTeDSL)

## 优化案例

按改动、上游实现和 H20 试法查阅 [优化案例](cases/fp8-moe.md)。

## 机制线索

指令级的症状与做法（含在 SM90 上不可用的项）见 [SM90 机制速查](sm90-mechanisms.md#fp8-moe)。
