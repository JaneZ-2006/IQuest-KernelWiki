<!-- tags: gemm, attention; symptoms: sync-stall; sm90: idea-only; evidence: neutral; bound: compute; role: method; needs: tensor-core; h20: untested -->
# umma_mainloop_wrap_segment_issue_floor：只夹住 wait 的 `%clock64` 打点法，把消费 warp 每拍的时间拆成「等待」和「wrap 段」，判断瓶颈是喂数还是发射

**适用** warp-specialized 的 TMA → MMA 主循环（mbarrier 环），想知道消费 warp 每个 k-block 的周期花在等 full barrier 上，还是花在自己的指令流上。这是**测量方法 + 驻留读数**，不是加速配方。
**SM90** 思路可用、指令不同：`%clock64`、`mbarrier.try_wait`、`elect.sync` 在 sm_90 可用，打点法和驻留环测法可照搬；条目的全部读数和分层结论来自 `tcgen05.mma` / `tcgen05.commit` / `tcgen05.fence`（sm_100 专有，单线程发射），不能搬到 sm_90，需自己重测。

## 症状

- 消费 warp 的等待不为零，其余周期落在没有标记的 wrap 段里，而你正准备去压 wrap 段。
- 想估算「每个 stage 多放几条 MMA（更大的 BK）」能摊薄多少每拍固定开销。
- 不对症：等待占每拍大部分（喂数受限，先看 producer / 环深）。

## 做法

每个 k-block 的周期 = **等待**（full mbarrier 上的 `try_wait`）+ **wrap 段**（wait 返回到下一次 wait 开始之间本 warp 自己的指令流）。只夹住 wait：wrap 段 = 循环总时间 − 等待之和（每拍只多两次 `%clock64` 读和一次 64 位加法，统计量在循环外写一次）。

```cpp
unsigned long long t0 = clk(), tw = 0;                 // clk() = mov.u64 %0, %clock64; (asm volatile)
for (int k = 0; k < KT; ++k) {
  const int s = k % S;
  const unsigned long long w0 = clk();
  mbar_wait(full0 + 8 * s, (k / S) & 1);               // only the wait is bracketed by w0 / clk()
  tw += clk() - w0;
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (elect_one()) { /* NU tcgen05.mma + tcgen05.commit(empty[s]) */ }
  __syncwarp();
}
const unsigned long long t1 = clk();
// wrap segment per k-block = (t1 - t0 - tw) / KT; write the statistics once outside the loop, never write gmem inside the loop
```

（`tcgen05.*` 两行是 sm_100 的消费体，sm_90 上换成自己的。）

**驻留环**测纯发射成本：producer 只把 S 个 stage 填一次，消费 warp 反复读已就绪的 stage（k ≥ S 时不再等待）：

```cpp
for (int s = 0; s < S; ++s) mbar_wait(full0 + 8 * s, 0);   // the whole warp waits once for the ring to fill
asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
if (elect_one()) {
  const unsigned long long t0 = clk();
  for (int k = 0; k < KT; ++k) issue_mmas(k, k % S);        // issue only MMAs, reading the ready stages over and over
  // per k-block = (clk() - t0) / KT
}
__syncwarp();
```

## 判据

得到每 k-block 的 (wait, wrap) 两个周期数。wait 占大头 → 喂数受限，改发射写法没用；wrap 接近驻留环读数 → 发射侧已无可压。改动后先跑数值比对，再做同 job 整 kernel A/B。

## 上游数字

sm_100 probe（M = 128, N = 64, bf16，单 CTA，`%clock64` 周期，同 job 事实记录）：
- 驻留环每 k-block（NU = 1 / 2 / 4）：每拍一个 `elect.sync` 区域 + `__syncwarp` 为 281 / 288 / 295（去掉每拍 fence 或多加一次 commit 无差别）；按 S = 4 / 8 展开（NU = 4）229 / 214；一个被选中的线程跑完整个驻留循环 53 / 101 / 197（每条 N = 64 的 UMMA 约 48 周期）。
- streaming 环（KT = 8, NU = 4）：常见写法每 k-block 共 459（wait 136 + wrap 324）；单线程跑整个循环 wrap 降到 288，但总数 526 反而更长——等待把它吃掉了。
- CTA pair 上三种形状（A 每拍 elect 区域 / B 单线程循环 / C 单线程 + 按 S 展开）：C 的每 k-block 总周期比 A 少 21–27%（驻留）/ 13–15%（streaming），但 streaming kernel 时间 22.45 / 22.70 / 22.48 µs 无差别；整 kernel gate 0.0120 → 0.0121 ms（+0.83%），在噪声内。**每拍省下的周期不是整 kernel 收益。**

## 陷阱

1. 打点夹的是 wait 而不是发射：写成「wait 返回时打一次、下次 wait 返回时再打一次」量到的是整个周期。
2. `%clock64` 是本 SM 的周期计数器，跨 CTA / SM 不可比，只比较同一线程内的差值；冷启动（第一次 launch）读数偏大，取后面的。循环内不要写 gmem。
3. wrap 段变短 ≠ 整 kernel 变快：streaming 环里省下的发射周期会变成等待。改发射写法前先确认瓶颈不是喂数。
4. 单线程跑整个循环时必须自己做 `try_wait`（`mbarrier.try_wait` 不是 `.aligned`，单线程可做）；循环后的 `.sync.aligned` 指令要等 `__syncwarp()` 之后由整个 warp 执行。

来源：ForgeKernel `hw_kb/cuda/sm100/umma_mainloop_wrap_segment_issue_floor.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（`PROBE PASS max_diff=0.0`，probe 未随发布包提供）；是测量方法 + 驻留读数，不是加速配方；pair 上三种发射形状的整 kernel 读数持平、无收益；架构 sm_100，未在 sm_90 上认证。
