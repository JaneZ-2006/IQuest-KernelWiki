<!-- kind: operator-guide; trust: upstream-measured; scope: 正式题 swiglu-backward 的优化起点 -->
# SwiGLU backward

关键词 `SiLU` `sigmoid` `gating` `backward` `vectorized load` `SFU`

## 计算与优化起点

若题面定义 `y = SiLU(g) * u`，令 `s = sigmoid(g)`、`p = g*s`，则 `du = dy*p`、`dg = dy*u*(s + p*(1-s))`。每元素复用 `s` 和 `p`，一次读 `g/u/dy` 并写两份梯度。优先保持 FP32 中间计算，按参考实现确定各次舍入的位置。如果 gate 带 alpha、clip 或 bias，按其定义重新推导。

| 症状 | 先试 | 验证 |
| --- | --- | --- |
| 多个点算子和中间张量 | 单 kernel、沿连续维展平并融合两路梯度 | launch 数与各中间 buffer 流量 |
| 大连续张量 | CUDA 试 16 B vector load/store，Triton 增大连续 tile，CuTe DSL 调 thread/value layout | 对齐与尾部，3 读和 2 写的有效带宽 |
| 字节吞吐低、exp 密集 | 比较每线程多个元素和不同 CTA 大小，以独立元素隐藏数学延迟 | exp 吞吐、寄存器、精度阈值 |
| 很小张量或多行短 stride | 控制 launch 数，沿 stride-1 分配 lanes，以多行填满 CTA | 小 shape 实测、stride 和输出别名 |

相同输入输出 dtype 为 `b` 字节时，最低逻辑流量为 `5 * N * b`，混合 dtype 分别计数。测试大正负值、接近零、尾部和题面要求的非连续布局。

## 上游实现

- CUDA C++ · 查 PyTorch 的对齐向量搬运，再将三输入两输出接到同一循环。 [PyTorch MemoryAccess.cuh](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/MemoryAccess.cuh)
- Triton · Liger 的 SwiGLU backward 展示单个 program 复用 gate 中间值。检查上游复用输入内存的约定与比赛输出接口。 [Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/swiglu.py)
- CuTe DSL · Elementwise apply 展示 contiguous tiled copy。用 4.3.5 可用的数学 intrinsic，并确保两个输出 layout 符合题意。 [CUTLASS Elementwise Apply](https://github.com/NVIDIA/cutlass/blob/v4.3.5/examples/python/CuTeDSL/ampere/elementwise_apply.py)

## 优化案例

按改动、上游实现和 H20 试法查阅 [优化案例](cases/swiglu-backward.md)。

## 机制线索

指令级的症状与做法（含在 SM90 上不可用的项）见 [SM90 机制速查](sm90-mechanisms.md#swiglu-backward)。
