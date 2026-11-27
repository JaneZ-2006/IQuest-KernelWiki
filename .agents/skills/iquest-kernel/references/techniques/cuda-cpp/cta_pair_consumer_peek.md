<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: partial; evidence: gain; bound: compute; role: technique; needs: cluster; h20: untested -->
# cta_pair_consumer_peek：`mbarrier.try_wait` 式的非阻塞 peek 只在「后面确实还有一次等待」时才发

**适用** 用 mbarrier 环做生产者/消费者流水（TMA 或 bulk 拷贝供数、warp 专职消费）的 kernel，循环体写成「等待 → 消费 → peek 下一槽」。
**SM90** 仅部分可用：`mbarrier.try_wait` / `test_wait` 在 sm_90 上有（下面的 `mbar_try_wait` 在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编），「最后一拍不要 peek」这条可用；条目的另一条（`cta_group::2` CTA 对共享 leader 的 barrier、follower 无权 peek）是 Blackwell 专有，不适用。周期数读自 sm_100，sm_90 上未测。

## 症状
数值全对、不死锁，但主循环结束后、epilogue 之前有一段固定的空等（每次调用一次，与 k-tile 数无关）。区分办法：把 k-tile 数加倍再测——漏掉「是否还有下一次等待」检查的代价不变；与 tile 数成正比的空等是另一类问题（对 CTA 对是 follower 在问永不完成的相位）。

## 做法
`mbarrier.try_wait` 是**可能阻塞**的：相位未完成时线程被挂起到系统时限才返回 false；真正立即返回的是 `mbarrier.test_wait`。所以 peek 只在后面还有一次等待时才发：
```cpp
uint32_t tok = mbar_try_wait(full[0], 0);                 // prologue peek: a wait follows
for (int k = 0; k < k_tiles; ++k) {
  const int s = k % STAGES; const uint32_t ph = (k / STAGES) & 1;
  if (!tok) while (!mbar_try_wait(full[s], ph)) {}
  /* ... issue MMA on stage s, release empty[s] ... */
  if (k + 1 < k_tiles)                                    // no peek on the last beat, which has no next wait
    tok = mbar_try_wait(full[(k + 1) % STAGES], ((k + 1) / STAGES) & 1);
}
/* commit accumulator -> epilogue */

__device__ __forceinline__ uint32_t mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
```

## 判据
静态看不出来（SASS 里都是 `SYNCS.PHASECHK.TRANS64.TRYWAIT`）。逐个检查源码里每个 `try_wait` 调用点：它后面是否真的还有一次等待？计时上：tile 数加倍，固定空等是否不变。

## 上游数字
B200（sm_100），单线程、相位永不到达：`try_wait` 约 **7800 个 SM 周期（约 5.2 µs，globaltimer）** 才返回 false；`test_wait` 和「对已完成相位的 `try_wait`」都是 **43 周期**。带 `suspendTimeHint`（1000 ns 和 100000 ns 两个设置）的 `try_wait` 同样约 5.2 µs，hint 没有缩短空轮询。2-barrier 环上，最后一拍裸 peek 与加了守卫的版本相差 **7782 周期（约 5.2 µs）**，K = 4 和 K = 16 相同——每次调用恰好一次挂起。

## 陷阱
1. 把 `try_wait` 当成免费查询。但**换成 `test_wait` 不是修法**，修法是根本不发这次 peek。
2. 循环体对称（等待 → 消费 → peek）时，最后一拍会多抄一次 peek，正好落在最后一次 MMA 和累加器提交之间。
3. 永假的 token 只能被产生、不能被下一次等待真的用到；把 peek 挪到循环头「让结构整齐」时要重新检查。
4. 每次调用约 5 µs 的固定代价，对端到端计时的小用例是可见的量级；在 sm_90 上的实际挂起时限条目未测。

来源：ForgeKernel `hw_kb/cuda/sm100/cta_pair_consumer_peek.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（`mbar-trywait-blocks`、`mbar-trailing-peek-fixed-cost`、`tma-pair2d`，探针未随发布附带）。
