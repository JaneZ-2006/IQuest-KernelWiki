<!-- kind: method; trust: h20-measured; scope: 小用例的固定开销清单与测量方法 -->
# 小用例的固定开销与测量方法

关键词 `launch` `per-case score` `wake-up` `spin barrier` `PDL` `host pointer` `noise` `Run probe`

正式赛逐用例计分，每个用例权重相同，单用例加速封顶 1.5 倍。小用例的耗时基本是固定开销，这一页讲它由什么组成、怎么压、怎么测。计分公式见 [初赛规则](../competition.md)。

## 评测时间由什么组成

- 计时用 CUDA event 夹住整个 `solution()` 调用：launch 之前的主机侧工作、kernel 之间的空隙、清零都计入，分配是否计入取决于它是否同步。每次迭代前输入是新的随机数，并且不在 L2 里。
- 评测机实测：评测时间约等于 kernel 内用 cudaEvent 自测的时间加每用例 5–8 µs。这段是 GPU 从空闲被唤醒的延迟，在自测里加空闲间隔可以复现，没有找到规避办法。
- 评测噪声 ±1.5–3%。同一份代码重复提交相差几个百分点是常态，小于这个量级的改进要重复几次才能确认。
- 主办方表示会锁频，锁频前测出的时序结论可能要重测。

## 固定开销清单

| 来源 | 量级 | 处理 |
| --- | --- | --- |
| 每多一次 launch | 数 µs（launch 调用加两个 kernel 之间的空隙） | 融合成一个 kernel；必须两个时用 PDL 或 kernel 内同步，见下 |
| `solution()` 里的同步调用 | 阻塞到设备空闲 | 不调用 `cudaDeviceSynchronize`、`cudaStreamSynchronize`、同步的 `cudaMemcpy` |
| 设备到主机拷贝 | 一次同步加一次往返 | 需要的元数据（`shape`、标量参数）本来就在主机侧，直接读 |
| `cudaMalloc` / `cudaFree` | 慢且可能同步 | 需要工作区时在第一次调用分配并保留，注意预热只跑一次 |
| 主机侧循环和计算 | 直接计入 | 只做定 grid 所需的几次整数运算 |
| grid 小于 SM 数 | 部分 SM 空闲 | 小用例也让 78 个 SM 都有 block，或确认单个 block 已经够快 |
| 自定义 stream | 主办方不推荐 | 用默认 stream |

## 两个阶段怎么合成一次

| 方案 | 条件 | 状态 |
| --- | --- | --- |
| 算法上合并成单遍 | 第二阶段不依赖全局结果 | 首选 |
| cooperative launch + `grid.sync()` | 用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 按实际 kernel 求驻留数，grid ≤ 驻留数 × SM 数，检查启动返回值 | 正式提交可用的单 launch 全局同步；评测机上的启动开销未测 |
| PDL：第二个 kernel 用 `cudaLaunchKernelEx` 加 `cudaLaunchAttributeProgrammaticStreamSerialization` | 第一个 kernel 里 `griddepcontrol.launch_dependents`，第二个入口 `griddepcontrol.wait` | 评测机实测：triplet-margin 256×16384 22.0 → 19.1 µs（比 kernel 内最后一个 block 汇总快）；上游 B200 上每对 kernel 7.99 → 5.54 µs |
| ~~普通 launch 加自旋屏障~~ | — | **不能用于正式提交**：普通 launch 不保证 block 同时驻留，可能死锁，超时退出会留下不完整结果。模拟赛里比两次 launch 快 5–25%，只作实验记录 |

驻留数的估算见 [H20 规格](../h20.md)（寄存器只是约束之一，以 occupancy API 的结果为准），两种正式做法的细节见 [归约](reduction.md)，PDL 的写法见 [SM90 机制速查](../sm90-mechanisms.md)。

## 接口陷阱

- 题库里 `shape` 这类小数组是主机指针，在 kernel 里解引用会报 illegal memory access。哪些题有，见 [题库速查](problem-bank.md)。
- 入口是 `extern "C" void solution(...)`，参数顺序和类型以编辑器给的为准。
- 平台对 `#include` 有白名单：`<cuda_runtime.h>`、`<cstdio>`、`<algorithm>`、`<stdint.h>` 通过，`<chrono>`、`<vector>`、`<unistd.h>`、`<ctime>`、`<math_constants.h>` 被拒。
- 禁用的排序调用按正则匹配源码，写在注释里也会被拒。
- 评测机按 `sm_90a` 编译（Run 探针实测 `__CUDA_ARCH__` 为 900）。本地要显式加 `-arch=sm_90a` 才能复现用到 Hopper 指令的代码。

## 没有 root 和 Nsight Compute 时怎么测

| 想知道 | 办法 | 需要 GPU |
| --- | --- | --- |
| 每线程寄存器数、有没有 spill | `nvcc -arch=sm_90a -c sol.cu -o sol.o`，再 `cuobjdump -res-usage sol.o` 看 `REG` 和 `STACK` | 否 |
| 内层循环的指令构成 | `cuobjdump -sass sol.o`，数 `LDG` / `STG` 的宽度、`FFMA`、`MUFU`、`LDL` / `STL`、回跳的 `BRA` | 否 |
| 每 SM 能驻留多少线程 | 寄存器数查表，或 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | 表：否 |
| 每次调用几次 launch、有没有隐藏的同步和拷贝、launch 到开始执行的排队时间 | `nsys profile --trace=cuda,osrt --sample=none --cpuctxsw=none --export=sqlite ./driver`，再 `nsys stats --report cuda_kern_exec_sum --report cuda_api_sum` | 是 |
| 是否内存受限 | 读写字节除以设备时间，对 3.5 TB/s | 是 |

旧版 nsys 遇到比它新的驱动会只记录 runtime 调用而不记录 kernel：导出的 sqlite 里没有 `CUPTI_ACTIVITY_KIND_KERNEL` 表时换新版，或者用 CUPTI activity API 自己写一个经 `CUDA_INJECTION64_PATH` 注入的跟踪器。DRAM 吞吐、缓存命中率和 stall 原因需要硬件计数器，这些工具都拿不到。

## 在评测机上做实验

Run 会回显 stdout，可以用来取设备信息和做小规模计时：把解法的入口改名，另写一个 `solution()`，在里面自己准备数据、用 cudaEvent 计时、`printf` 结果。使用时注意：
- Run 的定位是检查样例，规则说明不提供调试算力。保持低频，单次评测上限 300 秒，同一账号同时只能有一个评测。
- 自测时在两次调用之间留空闲间隔，才能复现评测里的唤醒延迟。
- 自测时间和评测时间差一个固定量，只用自测比较同一题的不同版本。
- 能在本地确定的（寄存器、SASS、正确性）不要占用评测机。
