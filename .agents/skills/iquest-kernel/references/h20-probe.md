<!-- kind: measurement; trust: h20-measured; scope: 评测机上实测的带宽上限、固定开销、同步与逐元素函数代价 -->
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

## 按瓶颈类型取舍

由本页数据归纳；检索工具按 `--bound` 取对应一节。先判断类型：`bytes` = 一次调用读 + 写的字节数，`t_mem = bytes / 3.55e12` 秒。
（测量条件：3.55 TB/s 是**拷贝探针**（读 + 写各一半，128 位访存，每线程 ≥ 2 个 load 在途，一次性 block）在比赛评测机上按评测顺序——输入冷、
输出冷、L2 里是清理留下的脏行、**没有设置持久化 L2**——测到的上限，2026-11-27 Run。同条件下只读是 3.47 TB/s、只写是 3.75 TB/s，所以只读为主的用例
按 3.47、只写为主的按 3.75 估更准。设置了持久化 L2 时起始状态不同：FAQ 第 78 条确认评测器会保留持久化 L2，被窗口覆盖的输入可能已在 L2 里，
上面的下限不再适用，要用同样的持久化配置重新测。）
实测时间 ≤ 约 1.3 × `t_mem` 是内存受限；实测时间在十几微秒以内（空 launch 就要 4.7 µs）是固定开销受限；其余是计算或同步受限。
同一道题的不同用例可以属于不同类型。

### bound: memory
- **评测时的状态（默认按这个想）**：输入和输出都是冷的，L2 里是刚写完的 160 MB 冲刷缓冲，全是脏行。每读进或写入一行都要先淘汰并回写一行脏数据。
- **默认做法一：读用带缓存提示的 load**（`ld.global.L1::no_allocate`，见 `cuda-cpp/load_cache_hint_dirty_l2`）。50 MB 只读 24.4 → 20.9 µs（L2 干净时 18.3），
  已经提交验证（triplet-margin 78.3 → 71.5 µs）。读多于写、单次调用读 ≥ 约 20 MB 时都先加上；12.6 MB 以下没有差别，读写各半的拷贝只有 1–2%。
- **默认做法二：把 GPU 填满，读和逻辑上的行解耦**（见 `cuda-cpp/fill_gpu_one_shot_chunks`）。「一行一个 block、block 内循环」在行少而长时
  （256 行 × 16384）只有 256 个 block，比只读下限慢 3–5 µs；用一次性的小 block 铺满整个数组、部分和另存，是下限 + 约 3 µs 以内。

- 时间下限是 `bytes / 3.55 TB/s`，到了这个数就停手。
- **不会更快**：换访存指令（`cp.async`、TMA bulk、`__ldg`；**例外是上面带缓存提示的 load**）、软件流水、读写分 warp、每线程在途 load 超过 2 条、挪动 store 的位置、限制驻留 block 数。
- **有用**：128 位访问（64 位慢 6%，32 位慢 35%）；一条 warp load 覆盖连续 512 字节（拆成 16 × 32 B 慢 14%，32 × 16 B 慢 161%）；
  每线程至少 2 条 load 在途（1 条慢 7%）；block 按地址顺序访问（乱序慢 4–6%）；数据只读一遍、留在寄存器里（工作集 ≥ 64 KB 时重读慢 41% 以上）。
- 带 block 级 barrier 时用 128 线程的 block（256 线程慢 0–8%，512 线程慢 11–48%）。
- exp、log、warp 内 shuffle 归约在这里不占时间；`1/x`、`sqrt`、`x*sigmoid(x)` 会多 37–45%，能合并或换写法就值得。

### bound: compute

- 逐元素函数整卡折算的每次求值时间：exp 0.7 ps，sqrt 1.2 ps，tanh 1.4 ps，1/x 1.4 ps，log 1.8 ps，erf 2.1 ps，x*sigmoid(x) 2.3 ps；乘以求值次数，与 `t_mem` 比较。
- 每线程寄存器 × block 线程数不能超过 65536（否则 launch 失败）；静态 `__shared__` 上限 48 KiB。
- 带 barrier 的 kernel 对 block 大小敏感：128 线程最稳，512 线程慢 11–48%。
- 张量核、TMA / mbarrier 流水这类做法的收益数字都来自上游在 H100 / B200 上的测量，本页没有对应的 H20 数据：按「未在 H20 验证」对待，先用探针或一次评测确认。

### bound: overhead

- 空 launch 4.7 µs；同一次调用里第二次 launch 再加 1.5 µs；一次阻塞的 32 字节 D2H 拷贝 11.3 µs；每个 block 约 0.6 ns（3 万个 block 是 24 µs，26 万个是 162 µs）。
- 所以：去掉一次 D2H 值 11 µs，合并一次 launch 值 1.5 µs 左右（PDL 的上限也是这个数），grid 压到几千个 block 以内。
- 1 MB、4 MB 的冷拷贝是 6.9、8.3 µs，已经贴着 launch 下限；这类用例只剩「少发 launch、少同步、grid 小」可做。

## 通用探针：由数据得出的规则


1. **固定开销**：一次空 launch 约 4.7 µs（78 个 block），每多一个 block 约 0.6 ns（26 万个 block 是 162 µs）。小用例的时间下限就是这个数；block 数上万时 block 调度本身开始可见。
2. **第二次 launch** 再加约 1.5 µs。
3. **一次阻塞的 D2H 拷贝（32 字节）约 11.3 µs**，相当于 2.4 次 launch；参数在设备上时，能不读回主机就不读。
4. **访存模式**：大尺寸拷贝最快的是「chunk copy T=256 loads/thread=2」，3.57 TB/s；朴素的 grid-stride 拷贝是 3.28 TB/s（慢 9%）。内存受限的题，把这个最快值当作时间下限：字节数 ÷ 3.57 TB/s。
5. **一条 warp load 的连续性**（相对 512 B 连续）：4 x 128 bytes +2%，8 x 64 bytes +6%，16 x 32 bytes +14%，32 x 16 bytes +161%。lane 要沿内存连续方向排。
6. **block 大小**（每线程 16 次 load）：32 线程 301 µs，64 线程 305 µs，128 线程 302 µs，256 线程 302 µs，512 线程 302 µs；1024 线程启动失败（每线程寄存器 × 线程数超过 SM 的寄存器堆）。
7. **读与写**：只读 3.47 TB/s，只写 3.75 TB/s（与拷贝的 3.55 同一套条件：评测顺序、L2 脏、未设持久化 L2）。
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
