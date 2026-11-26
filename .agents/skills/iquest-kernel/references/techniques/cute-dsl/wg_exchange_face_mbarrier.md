<!-- tags: gemm, attention; symptoms: sync-stall; sm90: sm_90a; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core, async-pipeline; h20: untested -->
# wg_exchange_face_mbarrier：同一 CTA 内 warpgroup 之间的交换面，每级一对 full/empty mbarrier，主循环里没有 CTA 级 barrier

**适用** 一个 CTA 里多个数学 warpgroup 按**功能**分工（WG0 → WG1 → WG2），上游 WGMMA 的累加器要成为下游 WGMMA 的操作数，交接面是 smem 里的 16-bit swizzled 面。
**SM90** 需 sm_90a：读侧是 WGMMA descriptor 直读；mbarrier 协议本身是 Hopper 通用的。

## 症状
- 每个 chunk 的交接写成 `cute.arch.barrier(..., number_of_threads=384)`（或 `NamedBarrier(384).arrive_and_wait`）：每 chunk 几次全员会合把三个 WG 锁成同一步调。
- SASS：稳态循环里有 `BAR.SYNC`，且会合发生在 consumer 与 consumer 之间而不是 DMA 与 consumer 之间。

## 做法
每个面每级一对 mbarrier，计数 = 该侧 warpgroup 的全部线程（128）。写侧：`wait(empty, 1-p) → 写 → fence → arrive(full)`；读侧：`wait(full, p) → 读 → wgmma wait → arrive(empty)`。

```python
STAGE = 2                                    # ring depth of each exchange face
# prologue: single-thread init (full/empty counts both = 128)
if wid == 0:
    with cute.arch.elect_one():
        for s in cutlass.range_constexpr(STAGE):
            cute.arch.mbarrier_init(_bar(bF0, s), 128); cute.arch.mbarrier_init(_bar(bE0, s), 128)
cute.arch.mbarrier_init_fence()
cute.arch.fence_view_async_shared()
cute.arch.sync_threads()                      # the only CTA-level rendezvous in the whole kernel

if wid < 4:                                   # WG0: write side of face0
    for i in cutlass.range(n_chunk):
        s = i % STAGE
        p = (i // STAGE) % 2
        ...                                    # compute this chunk's acc
        cute.arch.mbarrier_wait(_bar(bE0, s), 1 - p)
        publish(r2s, thr_r, sF0, stg, acc, s)           # f32 C fragment -> bf16 -> STSM x4
        cute.arch.fence_view_async_shared()             # generic-proxy STSM -> async-proxy wgmma
        cute.arch.mbarrier_arrive(_bar(bF0, s))         # every thread arrives on its own (128)
elif wid < 8:                                 # WG1: read side of face0 + write side of face1
    for i in cutlass.range(n_chunk):
        s = i % STAGE
        p = (i // STAGE) % 2
        cute.arch.mbarrier_wait(_bar(bF0, s), p)
        chain(mma, thr, acc, sF0[(None, None, s)], sB, 4, False)   # fence -> gemm xnk -> commit -> wait_group(0)
        cute.arch.mbarrier_arrive(_bar(bE0, s))         # release the slot only after reading
        cute.arch.mbarrier_wait(_bar(bE1, s), 1 - p)
        publish(r2s, thr_r, sF1, stg, acc, s)
        cute.arch.fence_view_async_shared()
        cute.arch.mbarrier_arrive(_bar(bF1, s))
```

对应的 PTX 指令：`mbarrier.init` / `mbarrier.arrive` / `mbarrier.try_wait.parity`、`fence.proxy.async`、`wgmma.commit_group` / `wgmma.wait_group`。WG 内部若还要段间同步，用 128 线程的 named barrier，宽度不能是 CTA 线程数。

## 判据
主循环 SASS 应为 `SYNCS.PHASECHK`（wait）+ `SYNCS.ARRIVE`（arrive）+ `HGMMA` + `STSM`，`BAR.SYNC` 只在前导里（探针契约：`BAR.*` ≤ 4）。

## 上游数字
只认证了接口正确性（两跳、9 chunk / 2 stage，`max_diff=0.0`，无挂死），**没有生产收益**：唯一一次放进生产树时门控窗口读数 **+7.3%**（变慢）、主 kernel 时间 +15%，条目明确说「去掉 CTA 级会合」的价值从未被隔离出来，采用前要做同作业 A/B。硬件型号条目未写。

## 陷阱
- arrive 计数写 1 → 相位提前翻转、数据错；写 384 → 永远填不满、死锁。相位写反则在第一个 chunk 死锁。
- 读侧的 `arrive(empty)` 必须在 `wgmma.wait_group` 之后：`cute.gemm` 发出时 descriptor 还没被读。
- 写侧每个线程都要在 arrive 之前发 `fence_view_async_shared()`；缺了会静默读到旧字节（数错、不崩、不稳定复现）。
- 所有不匹配都表现为死锁或静默错数，没有编译错误；验证时 chunk 数不能是 STAGE 的整数倍且环要绕不止一圈，否则相位错误测不出来。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wg_exchange_face_mbarrier.md`（Apache-2.0）。条目的认证状态：接口已验证（`PROBE PASS max_diff=0.0`，A/B/C/D 四项契约通过）；生产收益标为 [UNVERIFIED-BOUNDARY]，未验证。条目未写 DSL 版本。
