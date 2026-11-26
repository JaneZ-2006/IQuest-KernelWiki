<!-- tags: any, gemm, attention; symptoms: sync-stall; sm90: idea-only; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# teardown_subset_rendezvous_early_exit：收尾的会合只让相关的 warp 参加（具名 barrier 计数只覆盖子集），其余角色做完自己的事直接退出

**适用** 按 warp 分角色的 kernel，尾部有一个全 CTA 的 `__syncthreads()`，而它存在的唯一理由只涉及其中一部分 warp（条目里是「读过 TMEM 的 warp 都读完了才能 `tcgen05.dealloc`」）。
**SM90** 思路可用、指令不同：条目的资源是 Blackwell 的 TMEM（`tcgen05.alloc` / `tcgen05.ld` / `tcgen05.wait::ld` / `tcgen05.fence::*` / `tcgen05.dealloc`），sm_90 上都没有，也就没有「释放前必须会合」这个硬约束。能带走的只有 `bar.arrive` / `bar.sync` 子集会合的形状和计数规则。

## 症状
kernel 尾部有全 CTA 的 `__syncthreads()` / `bar.sync 0`（SASS：`BAR.SYNC.DEFER_BLOCKING 0x0`），把早就无事可做的角色（生产者 warp、空闲 warp）也拖着一起等。

## 做法
相关 warp 中的「读者」做非阻塞的 `bar.arrive`，「所有者」做阻塞的 `bar.sync` 后再做收尾动作；不相关的 warp 不参加，直接 `return`。条目的写法（已去掉 tcgen05 指令，保留 barrier 骨架）：
```cpp
// 8 warps; warps 4..7 share the resource (warp 4 owns it), warps 0..3 never touch it.
if (warp < 4) {                                  // other roles: leave once their own work is done
  /* ... */
  return;
}
/* ... warps 4..7 use the resource ... */
if (warp != 4) {
  asm volatile("bar.arrive 2, 128;" ::: "memory");   // the 3 reader warps arrive without blocking
  return;
}
asm volatile("bar.sync 2, 128;" ::: "memory");       // the owner waits for 3 readers + itself = 128 threads
/* ... owner-only teardown ... */
```
去掉 tcgen05 后的这个骨架已在本地用 CUDA 12.8 `-arch=sm_90a` 编译复核（仅编译，未运行）。

## 判据
`cuobjdump -sass`：子集形状是 `@P0 BAR.ARV 0x2, 0x80` + `BAR.SYNC.DEFER_BLOCKING 0x2, 0x80`，没有 `BAR.SYNC ... 0x0`；全 CTA 对照形状没有 `BAR.ARV`，有 `BAR.SYNC.DEFER_BLOCKING 0x0`。两种形状的数值回读都按位精确，数值区分不了它们。

## 上游数字
B200（sm_100）探针，148 个 CTA × 8 warp，每种形状连续 3 次 launch：回读 `max_diff=0.0`；子集形状下不相关 warp 退出时 592 / 592 个 warp 看到 0 个「完成令牌」（确实提前退出），全 CTA 对照 592 / 592 看到全部 4 个。**任何性能收益均未认证。**

## 陷阱
- 计数 N = 32 ×（arrive 的 warp 数 + sync 的 warp 数），`bar.arrive` 与 `bar.sync` 记在同一个计数器上。N 偏大 → 所有者永远等待（挂死）；N 偏小 → 提前放行，数值回读看不出来，只能对着参与者名单核对。不计入 N 的 warp 一次都不能 arrive。（条目注明：计数错误的后果没有在 GPU 上触发过。）
- 一个用途一个 barrier id：id 0 是 `__syncthreads()` 的，其它用途各用各的 id、计数和配对。
- 「不参加会合」不等于「随时可退」：发了 TMA load 的生产者要先等完在途 stage，发了 bulk store 的角色要 `cp.async.bulk.wait_group.read 0`，否则异步到达会落到已退出 CTA 的 smem 上。
- 判断「谁先退出」只信数据，不信 `%globaltimer` 时间戳：条目的对照形状里，barrier 之后取的时间戳反而比其它 warp 在 barrier 之前取的早约 11 µs（原因未找到）。

来源：ForgeKernel `hw_kb/cuda/sm100/teardown_subset_rendezvous_early_exit.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（5 条契约全部 PROBE PASS，探针未随发布提供），只覆盖单 CTA `cta_group::1` 的 TMEM 形状；`cta_group::2` 的 dealloc 握手、去掉末尾 cluster barrier 的条件、任何性能收益均未认证。
