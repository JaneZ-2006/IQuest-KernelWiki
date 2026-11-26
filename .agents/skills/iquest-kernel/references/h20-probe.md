# H20 评测机实测：访存、固定开销与同步的代价

关键词 `H20` `probe` `带宽上限` `launch 开销` `warp load 连续性` `barrier` `block 大小` `逐元素函数代价` `L2 冷热` `TMA bulk` `cp.async`

本页全部是 **2026-11-27 在比赛评测机（NVIDIA H20，78 个 SM，L2 60 MiB，每 SM 共享内存 228 KiB，寄存器 65536 / SM）上测到的数**，
不是规格表或其它卡上的外推。规格与估算方法见 [H20 规格](h20.md)，小用例的计时口径见 [小用例的固定开销与测量方法](general/fixed-overhead.md)。

## 怎么测的

- 把一份 CUDA C++「假解答」交给平台的 Run：它在 `solution()` 里自己分配缓冲、跑一组 kernel、用 CUDA event 夹住 launch 计时并 `printf`，
  Run 原样回显 stdout，不占提交次数（但占评测名额，一次只跑一个，单次上限 300 秒）。
- 每项 9 次取中位数。标「冷」的项每次计时前先写 160 MB 冲掉 L2 并把输出填 1.0（按 Tensara 评测源码理解的评测口径）。
  大尺寸 = 512 MB 读 + 512 MB 写。被测的是 nvcc 按 `sm_90a` 编译的 CUDA C++ kernel。
- 可信度：softmax 的两个用例上，探针预测与 Submit 实测相差 3% 以内（310 对 301 µs，31.7 对 33.4 µs）；同一 kernel 两次 Run 之间约 1% 漂移。
  口径没有与 Submit 逐项校准。
- **本地消费级显卡（实测 RTX 4070 Ti SUPER）上各写法的快慢排序与 H20 不一致**，那里几乎一切都是带宽受限。本地只用来验证正确性，结构要在评测机上选。

## 专项探针的结论

- **所有访存指令撞同一个上限，拷贝约 3.45–3.55 TB/s**：128 位 `LDG`/`STG`、`__ldg`、`cp.async`、非张量 TMA bulk 读 / 写，
  在 268 MB 读 + 268 MB 写上都是 154–159 µs。64 位读写慢 6%，32 位慢 35%。
  读写交错、读写分 warp、常驻循环 + 软件流水、TMA 两级流水都不更快；block 数少的循环写法更慢。**内存受限的题不要指望换访存指令提速。**
- **block 的访问顺序**：升序和降序一样，乱序慢 4–6%；用共享内存限制每 SM 驻留的 block 数没有影响。
- **内存受限时 exp 不占时间**；带 barrier 的 kernel 用 128 线程的 block 贴着拷贝上限，256 线程慢 0–8%，512 线程慢 11–48%。
- **数据留在寄存器里再用一遍 vs 重读**：靠缓存重读的三遍写法是 600 µs，对 305 µs。
- **store 放在哪、行怎么分给线程不影响时间**（5 种写法 304.3–305.8 µs）。
- **非张量 TMA bulk 拷贝（`cp.async.bulk`，不需要描述符）在评测机的 CUDA C++ 里可用且算对**。
- **`shape` 这类小整数数组参数是主机指针还是设备指针因题而异**：argmax 是主机指针（在 kernel 里解引用报 illegal memory access），
  softmax 是设备指针（在主机上解引用会让评测器以 -11 退出）。用 `cudaPointerGetAttributes` 判断。CuTe DSL 的解没有这个问题：张量形状是静态的，trace 时从 `input.shape` 读。
- 静态 `__shared__` 上限 48 KiB；每线程寄存器 × block 线程数超过 65536 时 launch 失败（下表里 1024 线程的几项「启动失败」就是这个原因）。

## 通用探针：由数据得出的规则


1. **固定开销**：一次空 launch 约 4.7 µs（78 个 block），每多一个 block 约 0.6 ns（26 万个 block 是 162 µs）。小用例的时间下限就是这个数；block 数上万时 block 调度本身开始可见。
2. **第二次 launch** 再加约 1.5 µs。
3. **一次阻塞的 D2H 拷贝（32 字节）约 11.3 µs**，相当于 2.4 次 launch；参数在设备上时，能不读回主机就不读。
4. **访存模式**：大尺寸拷贝最快的是「chunk copy T=256 loads/thread=2」，3.57 TB/s；朴素的 grid-stride 拷贝是 3.28 TB/s（慢 9%）。内存受限的题，把这个最快值当作时间下限：字节数 ÷ 3.57 TB/s。
5. **一条 warp load 的连续性**（相对 512 B 连续）：4 x 128 bytes +2%，8 x 64 bytes +6%，16 x 32 bytes +14%，32 x 16 bytes +161%。lane 要沿内存连续方向排。
6. **block 大小**（每线程 16 次 load）：32 线程 301 µs，64 线程 305 µs，128 线程 302 µs，256 线程 302 µs，512 线程 302 µs；1024 线程启动失败（每线程寄存器 × 线程数超过 SM 的寄存器堆）。
7. **读与写**：只读 3.47 TB/s，只写 3.75 TB/s。
8. **逐元素函数在内存受限时的代价**（冷、大尺寸，相对纯拷贝）：exp +1%，tanh +6%，1/x +37%，sqrt +37%，log +0%，x*sigmoid(x) +45%，erf +19%。接近 0 的说明算力有富余，不必为它做近似或查表。
9. **逐元素函数的纯计算代价**（数据在 L2 里、每个元素算 64 次，整卡吞吐折算成每次求值的时间）：exp 0.7 ps，tanh 1.4 ps，1/x 1.4 ps，sqrt 1.2 ps，log 1.8 ps，x*sigmoid(x) 2.3 ps，erf 2.1 ps。乘以元素数就是它单独需要的时间，可与内存时间比较来判断受限类型。
10. **warp 内 shuffle 归约**：相对纯拷贝 +0%。
11. **block 级归约 + 1 次 barrier（256 线程）**：相对纯拷贝 +1%。
12. **两次 barrier（256 线程）**：相对纯拷贝 +0%。
13. **按列经共享内存折叠 + exp、两次 barrier（256 线程）**：相对纯拷贝 +8%。
14. **带 barrier 的 kernel 对 block 大小敏感**：128 线程 301 µs，256 线程 306 µs，512 线程 376 µs，1024 线程 启动失败。
15. **读两遍 vs 留在寄存器里**（相对寄存器版，按每个 block 的工作集大小）：16 KB +2%，64 KB +41%，256 KB +50%，1024 KB +54%，4096 KB +73%。
16. **尺寸**（读 + 写各这么多）：1 MB：冷 6.9 µs / 热 6.5 µs；4 MB：冷 8.3 µs / 热 6.6 µs；16 MB：冷 15.1 µs / 热 11.1 µs；64 MB：冷 42.7 µs / 热 43.2 µs；256 MB：冷 155.0 µs / 热 154.3 µs；512 MB：冷 302.8 µs。小尺寸由 launch 决定，热数据（在 L2 里）更快的幅度见各项。

## 固定开销（无数据）

| 测量 | µs |
|---|---|
| back-to-back events (no launch) | 3.1 |
| empty kernel grid=1 block=256 | 5.0 |
| empty kernel grid=78 block=256 | 4.7 |
| empty kernel grid=624 block=256 | 4.8 |
| empty kernel grid=4096 block=256 | 7.0 |
| empty kernel grid=32768 block=256 | 24.2 |
| empty kernel grid=262144 block=256 | 162.1 |
| empty kernel grid=78 block=32 | 4.7 |
| empty kernel grid=32768 block=32 | 29.9 |
| two empty kernels grid=78 | 6.2 |
| cudaMemcpy D2H 32 bytes (blocking) | 11.3 |
| empty kernel + cudaMemcpy D2H 32 bytes | 13.9 |
| cudaMemsetAsync 4 MB | 6.3 |

## 访存模式：每线程同时在途的 load 数

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| grid-stride copy, 1024 blocks x 256 | 327.2 | 3.28 | +8% |
| grid-stride copy, 78*8 blocks x 256 | 315.2 | 3.41 | +4% |
| chunk copy T=256 loads/thread=1 | 323.3 | 3.32 | +7% |
| chunk copy T=256 loads/thread=2 | 300.4 | 3.57 | -1% |
| chunk copy T=256 loads/thread=4 | 302.1 | 3.55 | +0% |
| chunk copy T=256 loads/thread=8 | 302.2 | 3.55 | +0% |
| chunk copy T=256 loads/thread=16 | 302.1 | 3.55 | +0% |
| chunk copy T=256 loads/thread=32 | 302.1 | 3.55 | +0% |

## 一条 warp load 读多少连续字节

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| warp load = 512 contiguous bytes | 302.3 | 3.55 | +0% |
| warp load = 4 x 128 bytes | 307.7 | 3.49 | +2% |
| warp load = 8 x 64 bytes | 321.7 | 3.34 | +6% |
| warp load = 16 x 32 bytes | 345.8 | 3.10 | +14% |
| warp load = 32 x 16 bytes | 788.2 | 1.36 | +161% |

## block 大小

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| chunk copy block=32 loads/thread=16 | 300.7 | 3.57 | -0% |
| chunk copy block=64 loads/thread=16 | 304.6 | 3.52 | +1% |
| chunk copy block=128 loads/thread=16 | 302.2 | 3.55 | +0% |
| chunk copy block=256 loads/thread=16 | 302.2 | 3.55 | +0% |
| chunk copy block=512 loads/thread=16 | 301.9 | 3.56 | -0% |
| chunk copy block=1024 loads/thread=16 | 启动失败 | | |
| chunk copy block=32 loads/thread=4 | 299.7 | 3.58 | -1% |
| chunk copy block=256 loads/thread=4 | 302.7 | 3.55 | +0% |
| chunk copy block=1024 loads/thread=4 | 303.0 | 3.54 | +0% |

## 读 / 写 / 拷贝

| 测量 | µs | TB/s |
|---|---|---|
| read only (512 MB) | 154.7 | 3.47 |
| write only (512 MB) | 143.3 | 3.75 |
| copy (512 + 512 MB) | 301.9 | 3.56 |

## 逐元素函数，内存受限（冷，大尺寸）

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| copy | 302.9 | 3.54 | +0% |
| exp | 305.0 | 3.52 | +1% |
| tanh | 321.8 | 3.34 | +6% |
| 1/x | 413.7 | 2.60 | +37% |
| sqrt | 416.1 | 2.58 | +37% |
| log | 303.7 | 3.54 | +0% |
| x*sigmoid(x) | 440.2 | 2.44 | +45% |
| erf | 359.2 | 2.99 | +19% |

## 逐元素函数，计算受限（8 MB，数据在 L2，每元素 64 次求值）

| 测量 | µs | 相对基准 |
|---|---|---|
| x + c (baseline) | 32.9 | +0% |
| exp | 127.0 | +287% |
| tanh | 214.1 | +552% |
| 1/x | 222.2 | +576% |
| sqrt | 197.2 | +500% |
| log | 280.5 | +754% |
| x*sigmoid(x) | 336.4 | +924% |
| erf | 314.7 | +858% |

## 归约与同步

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| copy, no reduction (block=256) | 302.6 | 3.55 | +0% |
| per-warp sum, shuffles only (block=256) | 302.9 | 3.55 | +0% |
| block sum, 1 barrier (block=128) | 301.2 | 3.56 | -0% |
| block sum, 1 barrier (block=256) | 305.7 | 3.51 | +1% |
| block sum, 1 barrier (block=512) | 376.1 | 2.86 | +24% |
| block sum, 1 barrier (block=1024) | 启动失败 | | |
| block max + sum, 2 barriers (block=128) | 303.3 | 3.54 | +0% |
| block max + sum, 2 barriers (block=256) | 303.7 | 3.54 | +0% |
| block max + sum, 2 barriers (block=512) | 336.1 | 3.19 | +11% |
| block max + sum, 2 barriers (block=1024) | 启动失败 | | |
| per-column folds via smem + exp, 2 barriers (block=128) | 301.1 | 3.57 | -0% |
| per-column folds via smem + exp, 2 barriers (block=256) | 327.5 | 3.28 | +8% |
| per-column folds via smem + exp, 2 barriers (block=512) | 446.3 | 2.41 | +48% |
| per-column folds via smem + exp, 2 barriers (block=1024) | 启动失败 | | |
| block sum, 1 barrier (block=256, loads/thread=4) | 302.6 | 3.55 | +0% |
| block sum, 1 barrier (block=1024, loads/thread=4) | 301.9 | 3.56 | -0% |

## 留在寄存器里 vs 读两遍

| 测量 | µs | TB/s | 相对基准 |
|---|---|---|---|
| registers: block sum, 64 KB per block | 305.9 | 3.51 | +0% |
| read twice, 16 KB per block | 311.3 | 3.45 | +2% |
| read twice, 64 KB per block | 431.8 | 2.49 | +41% |
| read twice, 256 KB per block | 460.3 | 2.33 | +50% |
| read twice, 1024 KB per block | 471.8 | 2.28 | +54% |
| read twice, 4096 KB per block | 530.2 | 2.03 | +73% |

## 数据量：冷（评测口径）与热

| 测量 | µs | TB/s |
|---|---|---|
| copy 1 MB in + 1 MB out, cold | 6.9 | 0.30 |
| copy 4 MB in + 4 MB out, cold | 8.3 | 1.01 |
| copy 16 MB in + 16 MB out, cold | 15.1 | 2.23 |
| copy 64 MB in + 64 MB out, cold | 42.7 | 3.14 |
| copy 256 MB in + 256 MB out, cold | 155.0 | 3.46 |
| copy 512 MB in + 512 MB out, cold | 302.8 | 3.55 |
| copy 1 MB in + 1 MB out, warm | 6.5 | 0.32 |
| copy 4 MB in + 4 MB out, warm | 6.6 | 1.27 |
| copy 16 MB in + 16 MB out, warm | 11.1 | 3.02 |
| copy 64 MB in + 64 MB out, warm | 43.2 | 3.11 |
| copy 256 MB in + 256 MB out, warm | 154.3 | 3.48 |
