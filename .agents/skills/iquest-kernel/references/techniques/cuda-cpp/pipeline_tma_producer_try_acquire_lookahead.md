<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# pipeline_tma_producer_try_acquire_lookahead：TMA / bulk 生产者发完一拍后，用 `test_wait` 提前探一次下一拍要等的 empty，探到就跳过阻塞等待

**适用** mbarrier 环的生产者每拍都在阻塞等待上付一次「查询往返」，而 empty 通常早已释放。
**SM90** 可用：只用 `mbarrier.test_wait / try_wait`、`mbarrier.arrive.expect_tx`、`cp.async.bulk`，Hopper 上都有；周期读数是 B200（sm_100）上的，sm_90 上要重量。

## 症状
生产者循环每拍开头都是一次阻塞的 try_wait（SASS 里 `SYNCS.PHASECHK.TRANS64.TRYWAIT`），时间线上生产者等 empty 很短但每拍都有。或者：代码里把**一次性** `try_wait` 当「非阻塞探测」用。

## 做法
```cpp
__device__ __forceinline__ uint32_t mbar_test_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
// 生产者（单线程）
int stage = 0; uint32_t phase = 0;
uint32_t token = mbar_test_wait(&empty[0], 1u);       // 第一个 token 来自真实查询
for (int k = 0; k < K; ++k) {
  if (!token) mbar_wait(&empty[stage], phase ^ 1u);   // token 为假才阻塞
  mbar_arrive_expect_tx(&full[stage], BYTES);         // 永远要发：token 代替不了 arrive
  bulk_g2s(&slot[stage][0], src + k * ELEMS, BYTES, &full[stage]);
  if (++stage == S) { stage = 0; phase ^= 1u; }       // 先推进
  token = mbar_test_wait(&empty[stage], phase ^ 1u);  // 再探：与下一拍阻塞等待相同的 (stage, phase)
}
```
`smem_u32(p)` = `static_cast<uint32_t>(__cvta_generic_to_shared(p))`；`mbar_wait` 见 `mbarrier_wait_encoding`，`mbar_arrive_expect_tx` / `bulk_g2s` 见 `mbarrier_ring_unrolled_const_addr`（那里的版本直接收 32 位地址）。

## 判据
`cuobjdump -sass`：探测点是不带 `.TRYWAIT` 的普通 `SYNCS.PHASECHK.TRANS64`（test_wait 的形态，见 `mbarrier_wait_encoding`）。新环（S=4）的 token 序列应为 `[1,1,1,1,0]`。数值探针看不出用错 try_wait，只有周期测量能看出。

## 上游数字
B200，phase 未完成时一次性查询的返回时间中位数：`test_wait` **76 cycles**，无 hint 的 `try_wait` **7814 cycles**；带 suspendTimeHint 的一次性 try_wait 无论 hint 是 100 ns 还是 100 µs 都约 7924 cycles 后返回（hint 缩短不了这段挂起）。一次 test_wait 约 77 cycles，即 token 为真时省下的量。整核收益未认证。

## 陷阱
- 必须**先推进再探**。推进前探的是刚拿到的 stage，token 恒真，下一拍跳过等待、覆盖消费者还没读的槽（上游：前 5 个 token 为真、数据被覆盖、full 多 arrive 一次，随后两侧的有界等待都超时）。
- token 为真也必须 `arrive.expect_tx`；只发 `mbarrier.expect_tx`（不 arrive）+ 拷贝，full 永远不翻。
- 前瞻不会让 empty 更早释放：消费者慢时 token 序列是 `[1]*4 + [0]*12`，照样阻塞，无收益。
- 消费侧（发 MMA 的线程）不要在本拍计算前探下一拍的 full；要探就放在本拍提交之后，并且用 test_wait。

来源：ForgeKernel `hw_kb/cuda/sm100/pipeline_tma_producer_try_acquire_lookahead.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 8 条契约全部 PROBE PASS（token 语义、一次性 test_wait / try_wait 在 phase 未完成时的返回时间）；整核收益、cluster / multicast 版本未认证。
