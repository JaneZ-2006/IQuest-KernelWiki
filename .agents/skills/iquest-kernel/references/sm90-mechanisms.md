<!-- kind: mechanism; trust: upstream-measured; scope: 指令级做法速查（上游在 H100 / B200 上的读数） -->
# SM90 机制速查（摘自 ForgeKernel 知识库）

关键词 `SASS` `ptxas` `PDL` `cp.async` `mma.sync` `WGMMA` `setmaxnreg` `FSEL` `MUFU` `UBLKRED` `E4M3`

本页把 ForgeKernel `hw_kb/` 中与五道题有关的条目压成「症状 → 做法 → 数字」。条目原文见 [ForgeKernel hw_kb](https://github.com/OpenBMB/ForgeKernel/tree/main/hw_kb)（Apache-2.0，commit b2c8ae8），下文的条目名对应 `cutedsl/sm90/`、`cuda/sm100/` 或 `cutedsl/sm100/` 下的同名文件。

## 使用前提

- **测量条件** 数字都来自上游的探针，硬件为 H100 或 B200，没有一条在 H20 上测过。按「方向 + 量级」使用，在题目实际 shape 上重测。上游说明探针脚本未随仓库发布，无法从仓库复跑。
- **CuTe DSL 版本** 条目写明的版本只有 4.4.2 和 4.6.1，比赛镜像为 4.3.5。已知漂移：4.6.1 的 `cute.make_rmem_tensor` 旧名为 `cute.make_fragment`；`cute.arch.fence_proxy("async.shared", space="cta")` 的旧写法是 `fence_proxy(cute.arch.ProxyKind.async_shared, space=cute.arch.SharedSpace.shared_cta)`；`setmaxregister_decrease/_increase` 的旧名是 `warpgroup_reg_dealloc/_alloc`。在 4.3.5 上先打印 `inspect.signature` 再用。内联 PTX 的写法不随 DSL 版本变化。
- **CUDA C++ 的编译目标** 评测机按 `sm_90a` 编译：2026-11-21 在模拟赛的 Run 里实测 `__CUDA_ARCH__` 为 900、`__CUDA_ARCH_FEAT_SM90_ALL` 已定义、nvcc 13.0、设备 H20、78 个 SM。所以下表「`-arch=sm_90`」一列为 ✓ 的指令和 `sm_90a` 的指令在评测机上都可用。本地复现时必须显式加 `-arch=sm_90a`：不带 `-arch` 的 CUDA 13 默认目标是 sm_75（`__CUDA_ARCH__` 为 750），标 ✗ 的指令会被 ptxas 拒绝。下表在 CUDA 13.0 的 nvcc 上实测。Triton 和 CuTe DSL 按设备生成代码。正式赛当天值得用同一探针再确认一次。

| 指令或特性 | 不带 `-arch` | `-arch=sm_90` | 备注 |
| --- | --- | --- | --- |
| `cp.async`（含 src-size 零填充） | ✗ 需 sm_80 | ✓ `LDGSTS.E.BYPASS.128` | |
| `mma.sync` m16n8k16 | ✗ 需 sm_80 | ✓ | warp 级 Tensor Core |
| `cvt.rn.satfinite.e4m3x2.f32` | ✗ 需 sm_89 | ✓ `F2FP.SATFINITE.E4M3.F32.PACK` | |
| `cp.reduce.async.bulk` | ✗ 需 sm_90 | ✓ `UBLKRED.G.S.ADD.F32.RN` | |
| `griddepcontrol.launch_dependents / wait` | ✗ 需 sm_90 | ✓ `PREEXIT` / `ACQBULK` | PDL |
| `setmaxnreg` | ✗ | ✗，需 `sm_90a` | `sm_90a` 下得到 `USETMAXREG`（CUDA 12.8 实测） |
| 内联 `wgmma.fence / commit_group / wait_group` | ✗ | ✗，需 `sm_90a` | 要包在 `#ifdef __CUDA_ARCH_FEAT_SM90_ALL` 里（CUTLASS 的做法），不加守卫时即使 `-arch=sm_90a` 也报 not supported on target sm_90 |
| 256-bit `ld/st.global.v8.b32` | ✗ | ✗ 需 sm_100 | SM90 最宽为 `LDG.E.128` |
| `add/mul/fma.rn.f32x2`、`__ffma2_rn` | ✗ | ✗ 需 sm_100 | |
| `fma.rn.f32.bf16`、三输入 `max.f32` | ✗ | ✗ 需 sm_100 | SM90 上 `fmaxf` 链逐个生成 `FMNMX` |

## 通用（CUDA C++，小用例与访存）

| 症状 | 做法 | 上游数字与条件 |
| --- | --- | --- |
| 一次调用连发两个 kernel，后者读前者输出，中间有数 µs 空隙 | PDL：前者末尾 `griddepcontrol.launch_dependents`，后者入口 `griddepcontrol.wait`，后者用 `cudaLaunchKernelEx` 加 `cudaLaunchAttributeProgrammaticStreamSerialization`。只加属性不写 wait 是数据竞争（对照组 18944 次读全部读到旧值）。触发点提前反而更慢，放末尾。`pdl_griddepcontrol_launch` | B200：每对 7.99 → 5.54 µs；主 kernel 加短读者整体快约 6% |
| 先发的一批 `LDG` 有几个在 SASS 里落到第一条浮点指令之后 | ptxas 为省寄存器会把后用的 load 下沉。用依赖令牌钉住：把后几组结果字 xor 起来，与一个运行时为 0 的 kernel 参数相与，再或进先消费的字（整数域）。`ldg_issue_order_pin` | 12 组 load：未钉 4/12 下沉（REG 48），钉住 0/12（REG 56）。只认证了顺序，没有计时。注意 48 → 56 在 H20 上跨过一档驻留线程数 |
| 归约之后还有一串按下标的 `LDG` | 把每 lane 的元数据和 32 行 gather 作为一批在归约之前发出，谓词折进 `@p ld.global`，同样用令牌钉住。`post_wait_gather_single_trip` | 表大于 L2 时 412.8 → 343.0 µs（1.203×）；不加令牌反而更慢（451.9 µs） |
| `STACK > 0` 而 `REG` 远低于上限，SASS 有 `STL`/`LDL` | 线程私有数组只要有一次运行时下标读写，整个数组进栈帧。改成标量游标随产随用，或把读写两侧都 `#pragma unroll` 到静态上界并用 `if` 守卫。调 `__launch_bounds__` 或 `-maxrregcount` 无效。`rmem_array_runtime_index_local_frame` | 病例 STACK 40 / 47 条 `STL`；两种改法都回到 STACK 0 |
| 运行时上界的跨步小循环留有回跳 `BRA` | 运行时上界上的 `#pragma unroll` 完全无效。改成编译期次数 `ceil(MAX/threads)` 加运行时守卫。`strided_loop_static_trip_guard` | 指令数减少 44% / 23%，无计时认证 |
| 想把线程内归约拆成多条累加链 | 先比较「依赖深度 × 延迟」与「指令数 ÷ 发射率」。拆链只降前者并增加指令。nvcc 不会自动打包。`reg_chain_latency_vs_issue` | 每 SMSP 1 个 warp 时拆成树更慢；4 或 8 个 warp 时 2 条链略快。B200 读数，只看方向 |
| 怀疑 A/B 两个变体实际跑的是同一个实例 | 每个 CTA 把模板常量和 `%dynamic_smem_size` 等特殊寄存器写进预填 −1 的表，由主机核对。计时版本要编译掉。`launch_identity_stamp` | 调试手段 |

## SwiGLU backward

- sigmoid 每元素一次 `exp`，对应一条 `MUFU`。`mufu_f2fp_ffma2_issue_overlap` 的读数是 `MUFU.EX2` 每条约 9.65 个发射周期、依赖延迟约 23 周期，`F2FP` 打包约 2.65 周期，整段的下限由 MUFU 的发射决定，重排指令和换打包写法都没有收益（+0.5% 到 +21.7% 更慢）。所以每元素只算一次 sigmoid 并复用，优先减少 MUFU 条数。读数来自 B200。
- 三路输入的 load 先全部发出再计算。若 SASS 显示 load 被下沉到浮点指令之后，用上面的依赖令牌。
- gate 带 clip 或条件项时写成三元选择，见下节的 `FSEL` 条目。
- SM90 没有 256-bit 访存和 packed `f32x2`，别在这两条上花时间。主路径是每线程多个 `LDG.E.128`。

## Sink attention 与 Batch-invariant GQA

| 症状或阶段 | 做法 | 上游数字与条件 |
| --- | --- | --- |
| 掩码写成「有效位转 float 再乘加」，SASS 每列一条 `I2FP` | 写成选择。C++ 三元 `b ? x : PARK` 直接得到 `FSEL`；CuTe DSL 没有 select 原语，用内联 `setp.ne.s32` 加 `selp.f32`。无效列停在有限大负数（如 `-1e30`）而不是 `-inf`，并对空行加守卫，否则 `(-inf)-(-inf)` 得 NaN。带 sink 的行至少有一个有效项，空行守卫与 sink 的合并顺序要一起核对。`branch_free_select_mask` | 下游是 FFMA 链时 1.20×；下游是行最大值或 `ex2` 时无收益（0.965、1.011） |
| 行最大值写成 `if v > m` | `fmaxf` 或 `cute.arch.fmax`，每步一条 `FMNMX`，替代 `FSETP` 加 `FSEL`。`softmax_segment_ilp` | −1.2% |
| 逐字节读 16 个标志位 | 按 32 位或 128 位字读（`cute.recast_tensor(sFlags, Int32)`），基址需 16 B 对齐。`softmax_segment_ilp` | 循环体 `LDS` 17 → 2，−4.7% |
| 想把行求和改成 4 路部分和或两行交错 | 实测更慢，寄存器 227 → 245。它还会改变求和结合顺序：对 batch-invariant 题目，选定一种顺序后所有路径保持一致。`softmax_segment_ilp` | +3.8% 更慢 |
| S → P 的逐元素段指令过多 | 目标是每元素约 1 条 `FFMA` 加 1 条 `MUFU.EX2` 加 0.5 条 `F2FP`。行统计量每行取一次，scale 折进喂 `exp2` 的 FFMA（`exp2(s*C - m*C)`），`cute.math.exp2(..., fastmath=True)`，用 `cvt.rn.f16x2.f32 d, b, a` 成对打包（第一个源操作数进高半，顺序写反结果仍是有限值但不对）。`cfrag_elementwise_fastpath` | SASS 验收：`MUFU.EX2` 数等于元素数，`F2FP` 数等于元素数的一半 |
| tile 的 M 小于 64，或每个 warp 处理独立的小矩阵（decode、短序列） | warp 级 `mma.sync` m16n8k16：操作数在寄存器，同步，无 fence。可以把上一步的 fp32 累加器原地当作下一步的 fp16 A 操作数，省掉 smem 往返。CuTe DSL 用 `warp.MmaF16BF16Op(F16, F32, (16, 8, 16))`，按 `cute.arch.lane_idx()` 切片。不需要 TMA、warpgroup 和 `sm_90a`。`warp_mma_f16` | 数值探针通过，无计时 |
| 大 tile，要喂满 Tensor Core | TMA 载入 → mbarrier 管线 → WGMMA 的最小路径。WGMMA atom 的 M 必须为 64。`tx_count` 必须等于一个 stage 的总字节数：偏小是静默读到未到达的数据，偏大是挂起。未做 warp 分工时只有 stage 数不少于 k-tile 数才不死锁。`wgmma_tma_mbarrier` | H100 数值探针通过 |
| GEMM → 逐元素 → GEMM 的主循环里 Tensor Core 占空比低 | WGMMA 是异步的：`commit_group` 后用 `wait_group(1)` 代替每次 `wait_group(0)`，让逐元素段在下一个 GEMM 飞行时执行。触碰在飞的累加器是未定义行为。窗口内的代码要是中等长度的直线代码。`wgmma_deferred_wait` | 单变量 A/B 1.10×；窗口以阻塞等待开头时反而慢 0.9% |
| CTA 不少于 256 线程、生产者和消费者不对称、消费者 spill | `setmaxnreg` 在 warpgroup 间重分寄存器。需要 `__launch_bounds__(N, 1)` 两个参数齐全，否则 ptxas 静默丢弃该指令。配额是 8 的倍数，总和不超过线程数 × 入口上限，超配是静默死锁。需要 `sm_90a`。`warp_specialization` | 只认证了 spill 和正确性 |
| tile 数远多于 SM 数 | 每 SM 一个常驻 CTA 走静态蛇形表，供给环的下标和相位来自不清零的运行计数。任务到 CTA 的映射随 batch 大小变化：对 batch-invariant 题目，只有每个 tile 的算术自包含、边界按请求定义时才安全。`persistent_tile_loop_ring_continuity` | 单槽 −0.8%，双槽加提前发射 −5.8%（132 个 CTA，对应 H100） |

对 Batch-invariant GQA：上表中只改变指令形态或等待时机的条目（`FSEL`、`fmax`、`wait_group`、`setmaxnreg`）不影响每个请求的归约顺序。改变求和结合顺序的（多路部分和）和改变任务映射的（常驻 CTA）要按题面的一致性口径单独验证。

## ISA indexer

- 线程内维护 Top-k 候选表并按运行时位置插入，正是「运行时下标数组进栈帧」的病例形态。用 `cuobjdump -res-usage` 看 `STACK`，按通用表的两种改法处理。`rmem_array_runtime_index_local_frame`
- 打分后按下标取行时，先批量取下标，再背靠背发出取数。逐行「取下标 → 取行」的串行形式每行暴露一次显存往返。`gather_index_prefetch`、`post_wait_gather_single_trip`
- causal 或长度这类连续区间掩码，可以每趟算一次阈值，用带钳位的移位造 32 位位图，再按位测试驱动选择，替代每列一次比较。K=64 时指令数约 192 → 90。位移量不小于 32 时 C++ 的移位是未定义行为，要手工钳位。只在该段受发射率限制时有收益，上游没有给计时。`threshold_bitmap_predicate_select`（上游在 sm100 上认证，所用 PTX 与架构无关，SM90 的 ptxas 是否同样合成 `R2P` 未验证）
- 上游知识库没有覆盖 Top-k 选择算法本身，选择部分见 [ISA indexer](isa-indexer.md)。

## FP8 MoE

| 阶段 | 做法 | 上游数字与条件 |
| --- | --- | --- |
| 按路由取 token 行到 smem | 每线程 `cp.async` 16 B，行下标运行时给出，不需要 TMA descriptor。smem 用量很大时把缓存模式改成 `.cg`（`CopyG2SOp(cache_mode=LoadCacheMode.GLOBAL)`，SASS `LDGSTS.E.BYPASS`）。每个线程都要自己发 16 B，不能包在单线程分支里。`cp_async` | smem 213 KB 的 gather kernel 上 `.cg` 值 22% 设备时间；让相邻 lane 落在同一 32 B 扇区的两半，L2 读扇区 0.58×，生产树 −13.7% |
| 每个 expert 的 token 数不齐，tile 里有无效行 | `cp.async` 的第四个操作数 src-size 可以是寄存器：给 0 时目的 16 B 由硬件清零且不读源。源地址仍须合法（钳到第 0 行），谓词在同一行的各 lane 上必须一致。`cp_async_predicated_zfill` | 认证了数值和「不读源」，SASS 上没有 `ZFILL` 助记符 |
| 取行前要先读路由下标 | 两阶段：先无分支地钳位并取完一批下标，再背靠背发 `cp.async`，无效行用一条 `STS.128` 清零。下标也可以每 lane 持一个，用 `__shfl_sync` 广播。`gather_index_prefetch_predicated`、`gather_index_lane_owned` | 下标聚簇 +13.8%；lane 持有 3.394 → 3.211 ms（H100）；把下标暂存进 smem 反而慢 4% |
| SiLU-and-mul 后重新量化 | `div.rn.f32` 不是一条指令：它展开成 `MUFU.RCP` 加牛顿步加 `FCHK` 加条件跳转，每块切出一个基本块。scale 为 2 的幂时用整数位运算代替除法：`e = ((bits(amax) + 0x1FFFFF) >> 23) − 8`。任意 fp32 scale 时只保留「内层链避开 `div.rn`」这一条。E4M3 成对打包用 `cvt.rn.satfinite.e4m3x2.f32`，第一个源操作数进高字节。`tmem_chunk_e4m3_quant_chain` | 上游条目面向 sm100，TMEM 读回和 256-bit 写出不适用于 SM90；打包指令已在 `-arch=sm_90` 下确认可汇编 |
| combine：多个 CTA 往同一输出区域累加，SASS 里成片 `RED.E.ADD.F32` | `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32` 把一段连续 smem 原子加进显存，每行一条。只能由一个线程发出，多线程发出会静默翻倍。目标要预先清零，smem 地址不能是 swizzle 过的。跨 CTA 的求和顺序不确定，题面要求可重复或逐位一致时改用「每条 route 写 partial，再按固定次序累加」。`s2g_bulk_reduce` | 上游的两个计时都与其它改动捆绑（−1.8%、−2.2%），不是该指令单独的价格 |
| GEMM 输出写回 | fp32 累加器在寄存器里转换，`stmatrix` 写入 swizzle 的 smem，`fence_proxy` 加 barrier，再由一个完整 warp 发 TMA store。SM90 的 `stmatrix` 只有 16 位。`tma_store_epilogue` | 暂存面换 `K_SW128` −6.6% |
| 路由后的地址与记账运算挤占寄存器 | 只依赖 `blockIdx`、warp 下标和常量的整数链落在每 warp 的 uniform 寄存器里，不占每线程配额。种子里一个 `+ threadIdx` 会把整条链翻回普通寄存器，把它推到使用点。`uniform_reg_budget` | 认证了 `LDL/STL == 0` |

FP8 WGMMA 本身和分组 GEMM 的 tile 调度不在上游知识库的 SM90 条目里，见 [FP8 MoE](fp8-moe.md) 的上游实现。
