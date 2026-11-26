<!-- kind: operator-guide; trust: mixed; scope: 稠密矩阵乘类算子 -->
# 稠密矩阵乘

关键词 `GEMM` `FFMA` `tiling` `register blocking` `epilogue fusion` `mma.sync` `WGMMA` `precision`

适用题：matrix-multiplication、square-matmul、matmul-3d / 4d、matrix-vector、对角 / 三角 / 对称矩阵乘、matrix-power、gemm-relu、gemm-multiply-leakyrelu、matmul-swish 系列、matmul-sigmoid-sum、scaled-dot-attention，以及 mxfp8 / mxfp4 / nvfp4 的量化 GEMM。尺寸见 [题库速查](problem-bank.md)。

## 量级

| 题与最大用例 | 读写 | 带宽下限 | 运算量 | fp32 算力下限 |
| --- | ---: | ---: | ---: | ---: |
| matrix-vector 9216×4096 | 151 MB | 43 µs | 7.6e7 | 2 µs |
| gemm-relu B=1024 N=4096 M=4096 | 101 MB | 29 µs | 3.4e10 | 0.78 ms |
| scaled-dot-attention B=8 H=16 S=512 E=64 | 67 MB | 19 µs | 8.6e9 | 0.20 ms |
| matrix-multiplication 8192³ | 805 MB | 230 µs | 1.1e12 | 25 ms |
| mxfp8-gemm 8192×4096×8192 | 336 MB | 96 µs | 5.5e11 | FP8 Tensor Core 约 1.9 ms |

算力下限按 FP32 约 44 TFLOP/s、FP8 Tensor Core 约 296 TFLOP/s 计算，都是理论峰值。除 matrix-vector 和对角矩阵乘是内存受限外，这一族全部计算受限，H20 的算力约为 H100 的三分之一，所以这族题在评测机上比在 H100 上慢得多，每条乘加外的多余指令都直接体现在时间上。

## 精度是第一道选择

题库里的稠密矩阵乘输入输出都是 fp32，容差 rtol 2e-4 到 3e-3。Hopper 没有 fp32 操作数的矩阵乘指令（有的是 fp16、bf16、tf32、fp64、fp8 和整数）：
- 把 fp32 操作数降到 bf16（8 位尾数）或 fp16（11 位尾数）再做 MMA，是用降低精度换速度。结果是否落在容差内取决于数据分布，并且属于规则禁止的「利用容差的近似」的灰色地带。规则原文要求遇到歧义不自行选择较宽松的解释，先向主办方确认，再决定这条路走不走。
- 不降精度就是 fp32 `FFMA` 路径，下面的做法都针对它。
- 量化 GEMM 题（mxfp8 / mxfp4 / nvfp4）的输入本来就是低精度加 scale，Tensor Core 是正路，做法与 [FP8 MoE](../fp8-moe.md) 相同。

## fp32 FFMA 路径

- 两级阻塞：A、B 的 tile 读进 shared memory（每 CTA 上限 227 KiB），每线程在寄存器里持有一个小的输出块（如 4×4 或 8×4），内层循环每次从 shared memory 取一列 A 和一行 B，做外积累加。目标是每次乘加摊到约 1 条 `FFMA` 加远少于 1 次 shared memory 读。
- shared memory 的读用 `float4`（`LDS.128`），布局避开 bank conflict。
- 每 SM 的 `FFMA` 吞吐是 128 条每周期，要所有 warp 都在发 FFMA 才到峰值：检查占用率，寄存器块太大导致驻留线程减半会直接减半吞吐。寄存器数与驻留线程数的对应见 [H20 规格](../h20.md)。
- 输出块留在寄存器里直到 K 方向累加完，bias、ReLU、swish 等后处理在写回前就地完成（epilogue 融合），不落中间张量、不再 launch 一次。gemm-relu、matmul-swish、gemm-multiply-leakyrelu 都是这个形态。
- matmul-sigmoid-sum 的输出是标量：后处理和求和在 kernel 内完成，只写一个数。
- 小用例（512 量级）的 tile 数少于 78 个 SM 时，减小 tile 或把 K 方向切开，让每个 SM 都有 block。

## 结构化矩阵乘

- diagonal-matmul 是逐行缩放，内存受限，按 [逐元素映射](elementwise.md) 处理。
- 下三角 / 上三角：只对非零区域做乘加，循环上界随行变化，运算量约为稠密的三分之一到二分之一，tile 级别跳过全零块。
- symmetric-matmul 的 rtol 是 1e-6，但 atol 是 5e-3，实际由 atol 决定；利用对称性只算一半再镜像写出时，两半要逐位相同。
- matrix-power 是重复平方，512 和 1024 两档：中间结果放在预先分配的缓冲里，分配不要落在计时路径上。

## 注意力（scaled-dot-attention）

序列长 256 到 512、头维 64，QKᵀ 和 PV 是两个小 GEMM 夹一个 softmax。算子融合、在线 softmax 和掩码的做法见 [Sink attention](../sink-attention.md) 与 [SM90 机制速查](../sm90-mechanisms.md)；精度问题同上。

## 用 Tensor Core 时

评测机按 `sm_90a` 编译，`mma.sync`、TMA、WGMMA 在 CUDA C++ 里都可用，`wgmma` 与 `setmaxnreg` 要包在 `#ifdef __CUDA_ARCH_FEAT_SM90_ALL` 里。tile 的 M 小于 64 时用 warp 级 `mma.sync` m16n8k16，大 tile 用 TMA + WGMMA。各环节的做法和上游数字见 [SM90 机制速查](../sm90-mechanisms.md)。
