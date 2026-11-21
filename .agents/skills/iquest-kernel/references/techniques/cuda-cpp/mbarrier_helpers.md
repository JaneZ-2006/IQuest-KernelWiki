<!-- tags: any; symptoms: none; sm90: yes; evidence: static -->
# mbarrier_helpers：其它技巧页里用到的 mbarrier / bulk copy 辅助函数的定义

**适用** 其它技巧页的代码片段调用了 `smem_u32`、`mbar_init`、`mbar_arrive`、`mbar_arrive_expect_tx`、`mbar_wait`、`mbar_try_wait`、`bulk_g2s` 而没有给出定义时，用这一页的定义。
**SM90** 可用：全部是 sm_90 的 PTX（mbarrier、`cp.async.bulk`），不需要 `sm_90a`。

## 症状
不是优化技巧。照抄别的页的片段后编译报 `identifier "mbar_wait" is undefined` 之类的错误时来这里取定义。

## 做法
```cpp
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
```
最小用法（一个线程初始化 barrier 并发起 256 B 的 bulk 拷贝，所有线程等它完成）：
```cpp
// smoke use: one warp loads 256 B with a bulk copy and waits for it
__global__ void k(const float* g, float* o) {
  __shared__ __align__(16) float buf[64];
  __shared__ __align__(8) uint64_t bar;
  if (threadIdx.x == 0) { mbar_init(&bar, 1); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (threadIdx.x == 0) { mbar_arrive_expect_tx(&bar, 256); bulk_g2s(buf, g, 256, &bar); }
  mbar_wait(&bar, 0);
  o[threadIdx.x] = buf[threadIdx.x & 63] + (float)mbar_try_wait(&bar, 0);
  if (threadIdx.x == 999) mbar_arrive(&bar);
}
```

## 判据
`cuobjdump -sass` 里 `mbar_init` 是 `SYNCS.EXCH.64`，`mbar_arrive*` 是 `SYNCS.ARRIVE.TRANS64*`，`mbar_wait` / `mbar_try_wait` 是 `SYNCS.PHASECHK.TRANS64.TRYWAIT`，`bulk_g2s` 是 `UBLKCP.S.G`。上面两段合在一起用 CUDA 12.8 和 13.0 的 `nvcc -std=c++20 -O2 -arch=sm_90a` 编译通过，只做了编译检查，没有在 GPU 上运行。

## 上游数字
没有计时认证。这一页只是定义的汇总。

## 陷阱
- 各技巧页对这些函数的签名并不统一：有的页 `mbar_arrive` 接受的是已经转换好的 32 位 shared 地址而不是指针。照抄片段时按该片段的调用方式核对参数类型。
- `mbar_wait` 是不带挂起提示的自旋等待。等待方式的取舍见 `mbarrier_wait_encoding`，等待的作用域（`.acquire.cta` 还是 cluster）见 `mbarrier_wait_scope`。
- barrier 的初始化要在任何 arrive / wait 之前对所有线程可见：初始化后加 `fence.mbarrier_init.release.cluster` 和一次 `__syncthreads()`。
- `expect_tx` 的字节数必须等于随后挂在这个 barrier 上的 bulk 拷贝总字节数：偏小会提前放行，偏大会永远等不到。

来源：定义取自 ForgeKernel `hw_kb/cuda/sm100/` 的 `mbarrier_wait_encoding.md`、`elect_one.md`、`mbarrier_wait_scope.md`、`mbarrier_ring_rolled_loop.md`（Apache-2.0），`mbar_arrive` 的参数改成了指针以与其它函数一致。条目的认证状态：各条目自身在 B200 上有探针认证，这里的汇总片段只做了编译检查。
