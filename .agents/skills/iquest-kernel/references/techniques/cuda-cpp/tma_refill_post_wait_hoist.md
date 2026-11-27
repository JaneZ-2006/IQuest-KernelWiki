<!-- tags: gemm, attention; symptoms: sync-stall; sm90: yes; evidence: neutral; bound: compute; role: diagnostic; needs: async-pipeline; h20: untested -->
# tma_refill_post_wait_hoist：TMA producer 把下一拍的地址 / 坐标 / tx 字节数在 empty wait 之前算好，并用空的 `asm volatile("" : "+r"(v))` 钉住，防止编译器把它们沉回 wait 之后

**适用** warp-specialized 的 TMA → consumer 环形流水（rolled 循环、stage 或 box 行数是运行时值），producer 真的在等 empty、refill 段在关键路径上。
**SM90** 可用：`cp.async.bulk.tensor`、`mbarrier.try_wait` / `mbarrier.arrive.expect_tx`、`elect.sync`、内联 PTX 的 `"+r"` 约束都不是 Blackwell 专有；但窗口指令数和周期数是在 B200（sm_100）上读的，sm_90 上需重读 SASS。

## 症状

- SASS 里，empty wait 的 `SYNCS.PHASECHK.TRANS64.TRYWAIT` 之后、第一条 `UTMALDG` 之前，夹着一串 `IMAD` / `LEA` / `UIADD3` / `R2UR`。
- 某个 box 的行数 / stride / tx 字节数是运行时值，每拍都在 wait 之后重算。
- 反例（不属于本条）：producer 写成 `if (lane == 0) { 整个环形循环 }` 时，每条 `UTMALDG` 外面可能各包一圈 `ELECT` / `R2UR` / 回跳，那是 issuer 选择问题；不要因为看到 `ELECT` 就改 issuer 写法（条目读数：改成 elect 写法两次，gate 比值 −1.3% / −0.7%，均不利）。

## 做法

wait 之后其实只需要：一条 `mbarrier.arrive.expect_tx` + 每个 box 一条 `cp.async.bulk.tensor`。完整 barrier 地址、stage tx 字节数、每个 box 的 smem 目的地址、k 坐标都不依赖 wait 的结果，在 wait 前由整个 warp 算好并逐个 `pin()`。

```cpp
// fk-cuda-cflags: (no extra flags)
// Empty asm + read-write operand: this value must be in a register at this point of the volatile asm sequence,
// so it cannot be sunk below the later asm volatile (the wait) and computed there. Emits no SASS instruction.
__device__ __forceinline__ void pin(uint32_t& v) { asm volatile("" : "+r"(v)); }
__device__ __forceinline__ void pin(int& v)      { asm volatile("" : "+r"(v)); }

// producer: rolled ring loop (S slots, KB boxes per operand per beat); how the issuer is chosen is outside this entry (see the whole-kernel reading in "When needed")
#pragma unroll 1
for (int j = 0; j < T; ++j) {
  const int s = j % S;
  // ---- before the wait: all operands needed by this beat's issue
  uint32_t fb = full0 + 8u * s;
  uint32_t tx = stage_tx;                        // may be a runtime value
  uint32_t dX[KB], dY[KB];
  int kc[KB];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
    dX[kb] = sX + (s * KB + kb) * XBOX;
    dY[kb] = sY + s * Y_STAGE + kb * y_kb_bytes; // runtime stride
    kc[kb] = (j * KB + kb) * BK;
  }
  pin(fb); pin(tx);
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) { pin(dX[kb]); pin(dY[kb]); pin(kc[kb]); }

  if (j >= S) mbar_wait(empty0 + 8u * s, ((j - S) / S) & 1);   // hint-free try_wait loop

  // ---- after the wait: only expect_tx + bare TMA remain
  if (is_issuer) {                                // how the issuer is chosen is outside this entry
    mbar_expect_tx(fb, tx);                       // mbarrier.arrive.expect_tx.shared::cta.b64 _, [fb], tx;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) tma_load_2d(dX[kb], &tmX, kc[kb], x0, fb);
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) tma_load_2d(dY[kb], &tmY, kc[kb], y0, fb);
  }
}
```

`tma_load_2d` 是 `cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [dst], [tmap, {c0, c1}], [bar];`（tensor map 取 `const __grid_constant__ CUtensorMap` 参数的地址）；`mbar_wait` 是不带 hint 的 `mbarrier.try_wait.parity` 循环。

## 判据

`cuobjdump -sass`，数「empty wait 的 `TRYWAIT` → 本拍最后一条 `UTMALDG`」窗口内的地址整数运算（`UIADD3` / `UIMAD` / `ULEA`）：钉住后应明显减少（条目 13 → 4），同时 `R2UR` 会增多（2 → 10）。`pin()` 本身不产生 SASS 指令。输出必须逐字节不变。

## 上游数字

B200（sm_100）probe，四种写法输出逐字节相同（max_diff=0.0）。窗口指令数 / 地址整数运算 / `R2UR` / `UMOV` / wait 后周期数（`%clock64` 差，中位数）/ 单次 launch（两种行数）：

| 写法 | 指令 | 整数运算 | `R2UR` | `UMOV` | 周期 | launch |
|---|---|---|---|---|---|---|
| wait 后在 elect 体内算 | 52 | 13 | 2 | 18 | 105 | 21.06 / 27.50 µs |
| wait 前算 + `pin()` | 51 | 4 | 10 | 18 | 98 | 20.54 / 27.49 µs |
| wait 前算、不 `pin()` | 53 | 12 | 4 | 18 | 111 | 20.86 / 27.28 µs |
| wait 前算 + `pin()` + elect 提到循环外 | 46 | 4 | 10 | 18 | 79 | 21.10 / 27.50 µs |

**整 kernel 收益没有认证，实测持平**：单 CTA tcgen05 GEMM 上同 job 交错 A/B（多规模几何平均、冷 L2），循环全展开时 pinned / unpinned 9.350 / 9.341 µs，rolled 时 9.354 / 9.371 µs，四种组合相差 0.3% 以内。省的是每拍几条整数指令，不要指望在整 kernel 读数里看到。

## 陷阱

1. 只在源码里把计算挪到 wait 前不够：wait 是 `asm volatile(... : "memory")`，`memory` clobber 只约束访存，纯整数运算仍会被沉到 wait 之后（不 pin 的写法窗口里还有 12 条，比原地算还长）。
2. `pin()` 把值钉在**向量**寄存器里，发射前仍要 `R2UR` 搬进 uniform 寄存器；窗口里剩下的大头是 `UTMALDG` 操作数格式要求的 18 条 `UMOV`，预计算去不掉。
3. 把 elect 提到循环外窗口最短（46 条 / 79 周期），但整次 launch 没变快；同类改写在两个真实 kernel 上分别慢 0.7%（跨 job）和 1.09%（同 job）。窗口短不等于快。
4. 只对「rolled 循环 + 运行时 stage」有意义：producer 已按 S 手工展开（stage 是编译期常量）时地址已折叠成「基址 + 立即数」，pin 不省周期（wrap 段 210.7 vs 210.9）。另外即使槽已空，`arrive.expect_tx` 也必须发。

来源：ForgeKernel `hw_kb/cuda/sm100/tma_refill_post_wait_hoist.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（`PROBE PASS max_diff=0.0`，probe 未随发布包提供）；认证的只是 SASS 窗口形状和数值等价，整 kernel 收益未认证（真实 kernel 上同 job A/B 持平）；未在 sm_90 上认证。
