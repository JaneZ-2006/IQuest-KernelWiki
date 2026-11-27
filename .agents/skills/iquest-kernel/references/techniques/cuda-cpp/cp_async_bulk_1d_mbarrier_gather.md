<!-- tags: gather-select, attention, gemm, any; symptoms: load-sink, sync-stall; sm90: yes; evidence: static; bound: memory, compute; role: technique; needs: async-pipeline; h20: untested -->
# cp_async_bulk_1d_mbarrier_gather：不用 tensor map 的 1D bulk 异步拷贝，按索引表逐行 gather 进 mbarrier 记账的 smem 环

**适用** 「按索引表把整行搬进 smem」的供数：每行 ≥ 16 B 连续、目的地线性、tensor map 的 box 框不住（行号来自另一张表）。把每线程 LDG→STS（或每线程 16 B 的 `cp.async`）换成每行一条按字节计数的 bulk 拷贝。
**SM90** 可用：`cp.async.bulk`（非 tensor 形式）、`createpolicy`、mbarrier 是 Hopper 起就有的；条目的片段在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编（只编译，出 `UBLKCP.S.G`）。条目的 SASS 读数来自 sm_100。

## 症状
gather 供数段现在是 `LDG`+`STS` 或 `LDGSTS`，想要 `UBLKCP.S.G`（整段一条指令，完成由 tx-count 记账，消费侧只等一次相位翻转）。

## 做法
```cpp
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t nb, uint32_t mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(nb), "r"(mbar) : "memory");
}
// with an L2 policy: .L2::cache_hint + a 5th operand (64-bit policy, produced by createpolicy, built once per CTA)
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t nb, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1], %2, [%3], %4;" :: "r"(dst), "l"(src), "r"(nb), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}

// 2-slot ring, R rows per stage, two segments per row (A table 1024 B + B table 128 B), row pitch PITCH (multiple of 16 B)
constexpr uint32_t TX = R * (1024 + 128);                   // compile-time constant: out-of-range rows are issued and counted too
auto issue = [&](int slot, int tile) {                      // called by thread 0 only
  mbar_arrive_expect_tx(bar0 + 8 * slot, TX);               // arm first, then issue row by row
  for (int p = 0; p < R; ++p) {
    int rid = sIdx[tile * R + p];
    rid = rid - (rid & (rid >> 31));                        // negative index -> row 0 (branch-free)
    const uint32_t d = face + (slot * R + p) * PITCH;
    bulk_g2s(d,        A + (size_t)rid * 1024, 1024, bar0 + 8 * slot);
    bulk_g2s(d + 1024, B + (size_t)rid * 128,  128,  bar0 + 8 * slot);
  }
};
if (threadIdx.x == 0) issue(0, 0);
for (int c = 0; c < ntile; ++c) {
  const int cur = c & 1;
  while (!mbar_try_wait(bar0 + 8 * cur, (c >> 1) & 1)) {}   // phase = parity of the lap
  if (c + 1 < ntile && threadIdx.x == 0) issue((c + 1) & 1, c + 1);   // into the slot drained on the previous lap
  /* ... whole CTA reads face[cur] ... */
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");      // generic reads before the next lap's async writes
  __syncthreads();                                                   // the slot is reused only after it is drained
}
```
`mbar_arrive_expect_tx` / `mbar_try_wait` 是条目未给出定义的辅助函数（`mbarrier.arrive.expect_tx`、`mbarrier.try_wait.parity`）；barrier 用 `init(count = 1)`。目的地无 swizzle。

## 判据
`cuobjdump -sass` 里每段一条 `UBLKCP.S.G`（探针的 kernel 各 32 条静态指令）；带不带 `.L2::cache_hint` 操作码都一样，缓存策略在 SASS 里看不出来。

## 上游数字
没有计时认证：条目只认证了字节正确性和 SASS 形态，明确「不认证任何性能收益」，CUDA 侧没有计时读数。探针规模：4 个 CTA、2 槽环跑 3 个 tile、每 stage 64 行 × (1024 + 128) B。条目提醒：把 long-scoreboard 等待换成 barrier 等待不等于更快；单线程串行发几十条、只有一个 stage 在途的形状能否藏住延迟，必须在自己的 kernel 上同一次作业里计时。

## 陷阱
1. `expect_tx` 必须精确等于本 stage 发出的字节数；少发一条是**挂死**不是异常。哨兵下标（−1）要无分支地钳到合法行并照发，tx 才是常数。
2. 一个 stage 的所有拷贝由同一个线程发，只有该线程做 `arrive.expect_tx`。
3. 字节数必须是 16 的倍数，源和目的都要 16 B 对齐（条目认证的是 1024 B 和 128 B 段、行距 1168 B）。
4. 槽要排空后才能复用：消费者读完（`fence.proxy.async.shared::cta` + `__syncthreads`）之后才能往同一槽发下一圈。

来源：ForgeKernel `hw_kb/cuda/sm100/cp_async_bulk_1d_mbarrier_gather.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS max_diff=0.0`（探针未随发布附带）；只认证字节正确性和 SASS 形态，不认证性能；libcu++ 封装 `cuda::ptx::cp_async_bulk` 路径未认证。
