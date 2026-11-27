<!-- kind: operator-guide; trust: mixed; scope: 归约、归一化、前缀类算子 -->
# 归约、归一化与前缀

关键词 `norm` `argmax` `loss` `softmax` `spin barrier` `single pass` `tie break` `host pointer`

适用题：frobenius-norm、各种 loss、cosine-similarity、argmax / argmin、max / min / mean / sum / product-dim、softmax、log-softmax、l1 / l2 / rms / layer / batch-norm、cumsum、cumprod、running-sum-1d、histogram。尺寸见 [题库速查](problem-bank.md)。

## 三种形态

| 形态 | 例子 | 数据流 | 关键约束 |
| --- | --- | --- | --- |
| 归约成标量或小张量 | loss、cosine-similarity、按维归约 | 读一遍输入，输出很小 | 一次 launch；输出小时固定开销占比高 |
| 先全局归约，再用结果改写每个元素 | frobenius-norm、edge-detect 的全局最大值归一化 | 读一遍求统计量，再读一遍写出 | 两遍之间要全局同步 |
| 每行各自归约再改写 | softmax、log-softmax、l1 / l2 / rms / layer-norm | 行内两遍 | 行短时一行放进寄存器或 shared memory，一次 launch 完成 |

## 先全局归约再改写：两次 launch 融合成一次

朴素写法是两个 kernel：第一个求全局统计量，第二个归一化。两次 launch 之间有数 µs 空隙，逐用例计分时小用例吃满这段开销。

**正式提交的做法（二选一）：**
- **分阶段 kernel。** 第一个 kernel 只存部分结果，第二个 kernel 做全局步骤；用 PDL（`cudaLaunchKernelEx` 加
  `cudaLaunchAttributeProgrammaticStreamSerialization`，第一个 kernel 里 `griddepcontrol.launch_dependents`、第二个入口 `griddepcontrol.wait`）
  把第二个 kernel 的启动藏到第一个的执行里。评测机实测：triplet-margin 256×16384 的「拆行 + PDL 求均值」比 kernel 内「最后一个 block 汇总」快，22.0 → 19.1 µs。
- **cooperative launch。** 需要 kernel 内全局同步时，用 `cudaLaunchCooperativeKernel`（或 `cudaLaunchKernelEx` 加 cooperative 属性）启动，
  在 kernel 里用 `cooperative_groups::this_grid().sync()`。启动前用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 按**实际 kernel**（寄存器、共享内存、block 大小一起算）
  求每 SM 驻留数，grid 不超过 `驻留数 × SM 数`，并检查启动的返回值；放不下时 launch 直接报错，而不是死锁。

**不要用普通 launch 加自旋屏障。** 普通 grid 的 block 可以按任意顺序、并行或串行执行（[CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)），
即使按寄存器算下来放得下，也不保证所有 block 同时驻留：等待中的 block 占着 SM，没被调度的 block 永远执行不到，就会死锁；靠超时退出只会留下不完整的结果。
寄存器数也不是驻留数的唯一约束（还有共享内存、block 数上限）。grid 级同步按 [Cooperative Groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html#large-scale-groups) 用 cooperative launch。

*模拟赛实验记录（不能直接用于正式提交）：* edge-detect 和 frobenius-norm 曾用「普通 launch + 自旋屏障 + 超时」把两次 launch 融合成一次，快 5–25%；
其中一次 WRONG_ANSWER 就是 grid 超过驻留容量造成的。edge-detect 融合后的 kernel 是 61 个寄存器（每 SM 只驻留 1024 线程），frobenius-norm 是 32 个
（`block 1024 × grid 156`）。改成 cooperative launch 后性能是否保持，没有在评测机上测过。

第二遍重读输入的代价取决于它是否还在 L2 里（H20 的 L2 是 60 MiB）。公开题库里 frobenius-norm 的四个用例是 2、16、67、134 MB，edge-detect 是 3 到 64 MB：小用例第一遍读进来的数据第二遍可以命中 L2，大用例第二遍是又一次完整的显存读，这时「输入只读一遍」的写法（第一遍把数据留在 shared memory 或寄存器里能留多少留多少）才有差别。评测每次迭代前会冲刷 L2，所以第一遍总是冷的。

## 按维归约（argmax、max-dim、sum-dim 等）

- `shape` 是**主机指针**，在主机侧读出后按值传给 kernel，据此定 grid，只 launch 一次，不做设备到主机的拷贝。
- 约化维不是最后一维时，相邻输出列在内存里连续：每线程负责 4 个相邻输出列，用 `float4` 读，一个 warp 每次读连续 512 字节。
- 约化维是最后一维时，一行拆给若干 lane，各读一段，再用 `__shfl_xor_sync` 合并。
- argmax / argmin 是精确比较，平局取小下标：合并时值相等要比较下标，测试数据要含大量平局。NaN 的处理以参考实现为准。
- 循环展开 4 到 8 路，让多个 load 同时在途。小用例受延迟限制，大用例受带宽限制。
- 这套写法在 RTX 4070 Ti SUPER 上六个用例全部正确，大用例到本机带宽的约 92%。在评测机上 2026-11-16 的一次提交只拿到约一半分数，原因没有定位，block 和展开参数需要在 H20 上重新扫。

## 行内归约再改写（softmax、各种 norm）

- l1 / l2 / rms-norm 的行长是 1024 到 16384 个 float（4 到 64 KB）：一行可以整行放进一个 block 的 shared memory（每 CTA 上限 227 KiB），第一遍边读边存，第二遍从 shared memory 取，避免第二次读显存。
- 行很多且很短时，一个 block 处理多行，避免 grid 过小留空 SM。
- 题库的 softmax 带 `dim` 参数和主机指针 `shape`，约化维可以是任意一维：不是最后一维时行内元素在内存里不连续，按上一节的列向量化方式读。
- softmax 先减行最大值再取指数。行最大值用 `fmaxf`（每步一条 `FMNMX`），掩码用选择而不是乘法，见 [SM90 机制速查](../sm90-mechanisms.md) 的 attention 一节。
- 求和的结合顺序与参考实现不同会带来 1e-6 量级的差异，容差内可接受。cumsum / cumprod 的容差明显更宽（1e-2 量级），是为并行前缀留的余地。

## 归约成标量（loss 类）

- 输入 2^20 到 2^26 个元素，读两个张量、写一个标量，纯内存受限。
- 跨 block 汇总用每 block 一次原子加，或者末尾由一个 block 汇总小数组。fp32 原子加的顺序不确定，容差 1e-4 到 1e-5 时通常可以，要求更严时改成固定顺序的两级归约。
- histogram 是精确比较：每 block 在 shared memory 里做局部直方图，再原子合并，注意 bin 边界的浮点比较要与参考实现一致。
