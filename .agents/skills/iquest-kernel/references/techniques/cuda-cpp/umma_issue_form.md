<!-- tags: gemm, attention; symptoms: branch-loop, sync-stall; sm90: partial; evidence: mixed; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# umma_issue_form：单线程发射角色怎么选出那一个线程——`lane == 0` 分支 vs `elect.sync`，以及它在 SASS 和发射节奏上的差别

**适用** warp-specialized kernel 里「只让一个线程发」的角色：TMA / bulk copy producer（`cp.async.bulk(.tensor)`），在 sm_100 上还有 MMA issuer。
**SM90** 仅部分可用：`elect.sync` 和 `cp.async.bulk` 在 sm_90 可用（CUTLASS 的 `cute::elect_one_sync()` 就在 `include/cute/arch/cluster_sm90.hpp`）；但条目的正向读数主要来自 `tcgen05.mma` / `tcgen05.commit` 发射循环（`UTCHMMA`，sm_100 专有），sm_90 上只有 producer 一侧用得上，而条目对 producer 单独改写的整 kernel 读数是略慢。SASS 行为需在 sm_90 上重读。

## 症状

- 单线程角色写成 `lane == 0` 分支（包括嵌在 warp-uniform 分支里的 `lane == 0`）。
- SASS：`UBLKCP` / `UTMALDG`（sm_100 上还有 `UTCHMMA` / `UTCQMMA`）被 `ELECT`、`R2UR`、`PLOP3` 紧紧夹住，首尾发射指令之间有向后跳的 `BRA`；发射区间的指令数远多于发射指令数。
- 反触发：已经是某种 `elect.sync` 写法时，不要在 elect 写法之间互换（条目读数：换后整 kernel 慢 1.09%）。

## 做法

条目比较的写法：(a) `if (warp == W && lane == 0) { 整个发射循环 }`；(b) 外层 warp-uniform、内层仍是 `lane == 0`；(c) 外层按 warp 分、内层 `elect_one()` 一次，被选中的线程跑完整个循环；(d) 整个 warp 跑循环，每条发射指令的 asm 里用 `elect.sync` 做谓词；(e) 整个 warp 跑循环，每条发射前 C++ 级 `if (elect_one())`。推荐 (c)：

```cpp
// Spelling (c): split by warp on the outside (warp-uniform), elect.sync once on the inside; the selected thread runs the whole loop
__device__ __forceinline__ bool elect_one() {
    uint32_t pred;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "elect.sync _|p, 0xffffffff;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}" : "=r"(pred));
    return pred != 0;
}

if (warp == MMA_WARP) {                         // the condition is uniform across the whole warp
    if (elect_one()) {
        for (int k = 0; k < KB; ++k) {
            /* mbar_wait(full[s]) -> tcgen05.fence::after_thread_sync -> NU tcgen05.mma -> tcgen05.commit(empty[s]) */
        }
    }
    __syncwarp();                               // the other 31 lanes wait here for the selected lane to come back
}

// Counter-examples (a) / (b): numerics right, but every MMA / copy is surrounded by ELECT + R2UR + back jump
//   if (warp == MMA_WARP && lane == 0) { for (...) { ... } }
//   if (warp == MMA_WARP) { if (lane == 0) { for (...) { ... } } }
```

循环体注释里的 `tcgen05.*` 是 sm_100 的；sm_90 上循环体换成 producer 的 wait → `arrive.expect_tx` → `cp.async.bulk`。

## 判据

`cuobjdump -sass`：发射区间内的 `ELECT` 数、指令数、向后 `BRA` 数。条目 probe B：(a)/(b) 为 `ELECT` 9、区间 46 条、3 个向后 `BRA`；(c) 为 `ELECT` 6、区间 6 条、0 个向后 `BRA`。但 **SASS 计数不能判断哪种写法更好**（(d) 的指令、`R2UR`、`BRA` 都更多却更快），最终以计时为准。数值结果在 (a)–(e) 间逐位相同，验证不了写法。

## 上游数字

B200（sm_100）上的 probe，同 job 事实记录：
- probe B（单 CTA，4-stage 1D bulk copy 环，producer 与 MMA issuer 一起换，K = 16384，grid = 148）：设备时间 (a) 101.54 µs，(b) 101.02 µs（0.995），(c) 75.89 µs（**0.747**）。(a) 与 (b) 的 SASS 计数完全相同。
- probe A（每 UMMA 周期数，N = 64 / N = 256）：(a)/(b) 124.8 / 127.9；(d) 69.6 / 127.9；(e) 145.1 / 145.1——(e) 比 lane 分支还慢；N = 256 时 (a) 与 (d) 持平（发射段不是瓶颈时换写法没用）。
- 真实 kernel（`cta_group::2`，只改 MMA issuer）：(a)→(d) −1.5% 和 −2.1%；(a)→(c) 0.0111 → 0.0098 ms（−11.7%）。
- **只改 tensor TMA producer**（`lane == 0` → elect，单 CTA GEMM，两次）：SASS 里 `UTMALDG` 之间的 `ELECT` 消失，但 gate 比值都略慢（−1.3% / −0.7%，跨 job，噪声边缘）。条目的 probe 不覆盖 `UTMALDG`，不要把它当成改 producer 的依据。

## 陷阱

1. `elect.sync` membermask 里的每个 lane 都必须执行它：不要在 `if (lane == 0)` 里执行 `elect.sync`；换写法时把 lane 分支**整个删掉**。
2. (c) 之后要 `__syncwarp()` 把其它 lane 收回来，再执行任何 `.sync.aligned` 指令。
3. (d) 漏写谓词 = 每个 lane 各发一次；对 count-1 的 mbarrier 则是 32 个 lane 都 arrive，phase 一次前进好几步。
4. PTX ISA 只保证 `elect.sync`「恰好选出一个」，不保证每次是同一个 lane（条目机器上实测总是掩码里最低的 lane）；需要多条指令落在同一线程时用 (c)。

来源：ForgeKernel `hw_kb/cuda/sm100/umma_issue_form.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证，两个 probe 均 `PROBE PASS max_diff=0.0`（probe 未随发布包提供）；覆盖单 CTA `cta_group::1`、`kind::f16` 的 UMMA 发射循环和 1D bulk copy producer；`cta_group::2` 的发射写法、与「每 k-block 一个 `elect_one()` 区域」的同 probe 比较未认证；未在 sm_90 上认证。
