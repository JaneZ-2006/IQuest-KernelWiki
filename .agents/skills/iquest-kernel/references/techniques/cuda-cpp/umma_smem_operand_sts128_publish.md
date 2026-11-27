<!-- tags: gemm, attention, fp8-quant; symptoms: none; sm90: idea-only; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# umma_smem_operand_sts128_publish：寄存器里算出来的 bf16 MMA 操作数，用手写 `st.shared.v4` 写成与 TMA `SWIZZLE_128B` 逐字节相同的 smem 面，再经 `fence.proxy.async` 发布给 MMA

**适用** MMA 的 A（或 B）操作数不是 TMA 搬进来的，而是 warpgroup 在寄存器里算出来的（逐元素变换、在线量化、上游 MMA 的结果），要通过和 TMA 面相同的 K-major SW128 描述符喂给下一条 MMA。
**SM90** 思路可用、指令不同：SW128 字节映像公式、`st.shared.v4.b32`、`fence.proxy.async.shared::cta` 不依赖 Blackwell（本地 sm_90a 编译得到 8 条 `STS.128` + `MEMBAR` + `FENCE.VIEW.ASYNC.S`）；但条目的消费者是 `tcgen05.mma`、发布段里的 `tcgen05.fence` 是 sm_100 专有。条目没有说明 sm_90 的 `wgmma` 读同一张面时需要哪些 fence / 描述符字段，必须自己验证。

## 症状

- MMA 读到陈旧 / 部分陈旧的数据：缺 `fence.proxy.async`。
- 结果以 8 行为一组错位：swizzle 映像写错了（块号没有与 `row % 8` 异或）。

## 做法

面 1024 B 对齐；第 m 行的第 c 个 16 B 块（元素 k = 8c .. 8c+7）位于

```
    off(m, c) = m * 128 + ((c ^ (m % 8)) * 16)          // SW128: 16 B block number XOR address bits [7,10)
```

一行 64 个 bf16 = 8 条 `st.shared.v4.b32`。唯一的硬约束：**每个写线程在自己最后一次写之后做 `fence.proxy.async.shared::cta`**（MMA 走 async proxy，`st.shared` 走 generic proxy），然后才与发 MMA 的线程同步。

```cpp
__device__ inline uint32_t sw128(uint32_t off) { return off ^ (((off >> 7) & 7u) << 4); }

const int m = threadIdx.x;                                     // thread = one row of the face (128 threads)
#pragma unroll
for (int c = 0; c < 8; ++c) {
  uint32_t w[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) w[q] = pack_bf16x2(a(m, 8 * c + 2 * q), a(m, 8 * c + 2 * q + 1));
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "r"(sA + sw128(m * 128 + c * 16)), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // every writing thread, after its last write
asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
__syncthreads();                                               // or: __syncwarp per warp + one lane arriving on a full mbarrier
```

`tcgen05.fence::before_thread_sync` 一行是 sm_100 专有，sm_90 上不存在这条指令。`sA` 是面的 32 位 shared 地址；`pack_bf16x2` 是 `cvt.rn.bf16x2.f32` 的成对转换（偶数元素在低半）。

## 判据

`cuobjdump -sass`：每线程 8 条 `STS.128`，发布段是 `MEMBAR` + `FENCE.VIEW.ASYNC.S` + `BAR.SYNC`。看每条 `STS.128` 前有没有 `LOP3` / `SHF`，判断地址是否在循环体里被重算（线程固定在一行时，`sA + m*128` 和异或量 `(m%8)<<4` 是线程常量）。数值上要与「同一张面由 TMA 落地」的结果逐位比对。

## 上游数字

没有计时认证。sm_100 probe：`PROBE PASS max_diff=0.0`（`D1-operand-sts128-sw128`：A 面由 128 个线程各 8 条 `STS.128` 写入，B 面由 TMA 落地，两次 launch 逐位精确）。

## 陷阱

1. 面必须 1024 B 对齐（swizzle 相位从 1024 B 边界起算），否则描述符的 base offset 字段不再是 0。
2. fence 的位置：本线程**最后一次** `st.shared` 之后、同步之前，每线程每轮一次；插在几次写之间只覆盖它之前的写。
3. 用 mbarrier 发布、每个 warp 只 arrive 一次时：先 `__syncwarp()` 再选一个 lane arrive，barrier 的 count = 写 warp 数；每个写线程都要自己 fence，只有 arrive 的那个 lane fence 是不够的。
4. 写面的角色在复用这张面之前必须等 MMA 读完（条目里是发 MMA 的线程向「面已空」mbarrier 做 commit，写面角色下一轮先等它）。

来源：ForgeKernel `hw_kb/cuda/sm100/umma_smem_operand_sts128_publish.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（cell `sts`，`PROBE PASS max_diff=0.0`，probe 未随发布包提供）；架构 sm_100，消费者为 `tcgen05.mma`，未在 sm_90 / `wgmma` 上认证。
