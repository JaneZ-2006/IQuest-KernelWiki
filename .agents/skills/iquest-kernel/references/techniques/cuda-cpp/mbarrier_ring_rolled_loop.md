<!-- tags: gemm, attention, gather-select, any; symptoms: branch-loop, sync-stall, slow-math; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# mbarrier_ring_rolled_loop：S 槽 mbarrier 环的生产者/消费者循环——保持滚动（`#pragma unroll 1` + 运行时 stage/phase）还是让编译器展开

**适用** TMA / bulk 拷贝 → mbarrier 环的生产者和消费者循环，trip count 是运行时值或很大。
**SM90** 可用：1D `cp.async.bulk` + `mbarrier.arrive.expect_tx` + `try_wait.parity` 都是 Hopper 起就有的指令。条目的 SASS 计数和计时来自 B200 / nvcc 13.1，sm_90 上要重读。未覆盖：tensor-map TMA、cluster 版本；条目里唯一的整 kernel 读数来自 `cta_group::2` tcgen05 GEMM（Blackwell 专有）。

## 症状
- SASS 里 `BLKCP` / `UTMALDG` 和 `SYNCS.PHASECHK` 的条数是一拍的整数倍、并随问题规模（K）变化：编译器把常数 trip 的循环展开了。
- 滚动循环里每拍由 k 计算 `s = k % S; ph = (k / S) & 1`，S 不是 2 的幂，SASS 里有 `IMAD.HI`。

## 做法
每拍 `stage = k mod S`，stage 回绕时 `phase` 翻转；生产者以 `phase ^ 1` 等 `empty[stage]`，消费者以 `phase` 等 `full[stage]`，都从 `phase = 0` 开始（生产者前 S 次等待在新 barrier 上立即通过，不需要序幕和尾循环）。
```cpp
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// mbar_init / mbar_arrive / mbar_wait: not defined in the entry (mbarrier.init / arrive / try_wait.parity loop)

template <int S>
__global__ void ring(const int* __restrict__ src, long long* out, int K) {
  __shared__ __align__(128) int slot[S][256];        // 1 KB / slot
  __shared__ __align__(8) uint64_t full[S], empty[S]; // table length = 2*S
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  int stage = 0; uint32_t phase = 0;
  if (warp == 0) {
    if (lane == 0) {
#pragma unroll 1
      for (int k = 0; k < K; ++k) {
        mbar_wait(&empty[stage], phase ^ 1u);          // new ring: the first S waits pass at once, no prologue
        mbar_arrive_expect_tx(&full[stage], 256 * 4);  // arm first, then issue the copy
        bulk_g2s(&slot[stage][0], src + (size_t)k * 256, 256 * 4, &full[stage]);
        if (++stage == S) { stage = 0; phase ^= 1u; }
      }
    }
  } else {
    long long acc = 0;
#pragma unroll 1
    for (int k = 0; k < K; ++k) {
      mbar_wait(&full[stage], phase);
      const int4* p = reinterpret_cast<const int4*>(&slot[stage][0]);
      int4 a = p[lane * 2], b = p[lane * 2 + 1];
      acc += (long long)a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
      mbar_arrive(&empty[stage]);                      // count = 32: once per lane
      if (++stage == S) { stage = 0; phase ^= 1u; }
    }
    out[lane] = acc;
  }
}
```

## 判据
`cuobjdump -sass`：滚动 = 拷贝点（`BLKCP`）= 1 且计数不随 S、K 变化（探针：`BLKCP` 1、`PHASECHK` 4、160–168 条指令）。不要把 `PHASECHK` 当「每次等待一条」（一次等待可能降成一条 TRYWAIT 加重试块里的几条）。计数器写法：没有 `IMAD.HI`，回边上多一条 `ISETP` + `SEL`。

## 上游数字
B200 / nvcc 13.1，单 CTA：
- 不写 pragma、K 是编译期常量：K=16 时 `BLKCP` 16、`PHASECHK` 40、520–568 条指令；K=32 时 32 / 72 / 840–888。
- **滚动不自动更快**（同作业、10 次中位数、含 launch 开销）：S/K = 3/16 滚动 10.85 µs 对展开 9.25 µs；4/32 13.04 对 11.50；6/32 13.06 对 10.77。滚动换来的是代码量与 S、K 无关和支持运行时 trip count。
- 计数器 vs 每拍由 k 计算：S 非 2 的幂时计算写法每 kernel 2 条 `IMAD.HI`，计数器写法 0 条；玩具的每拍周期差只有几个周期、方向不一，不能当判据。唯一的整 kernel 读数（`cta_group::2` tcgen05 GEMM，S 非 2 的幂）：两个循环都换成计数器后门控窗口快 10.9%，收益来源未被隔离。

## 陷阱
1. phase 只在 stage 回绕时翻转；每拍都翻或忘了翻：等待永不完成（挂死）或读到上一圈的陈旧数据（静默出错）。拷贝的 gmem 源用 k，smem 槽地址和两个 barrier 用 stage，三处要出自同一个 (stage, phase)。
2. 先 `arrive.expect_tx` 再发 `cp.async.bulk`；期望字节数必须等于本拍落地的全部拷贝字节，否则 full 永不翻转（多了）或提前翻转（少了，消费者读到半满的槽）。
3. 想要滚动就在**两个循环**上都写 `#pragma unroll 1`，并始终数 SASS 里的拷贝点来验收：不写 pragma 不一定展开（循环体里有运行时 trip 的内层循环时另一探针只读到 1 个拷贝点），写了 pragma 则一定不展开。
4. 退出前等最后一圈落地：生产者发完就退出、CTA 先于在途拷贝结束时，拷贝会写进已释放的 smem。

来源：ForgeKernel `hw_kb/cuda/sm100/mbarrier_ring_rolled_loop.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（3 项契约全部 PROBE PASS，探针未随发布附带）；「不写 pragma 也可能保持滚动」和「计数器 vs 计算」分别来自另外两个 CUDA 探针，后者只认证数值和 SASS 形态；未覆盖 tensor-map TMA、tcgen05.mma 消费侧、2-CTA 对 / cluster 版本。
