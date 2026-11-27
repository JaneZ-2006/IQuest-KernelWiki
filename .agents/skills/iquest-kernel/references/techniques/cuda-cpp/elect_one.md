<!-- tags: gemm, attention, gather-select, any; symptoms: sync-stall; sm90: yes; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# elect_one：用 `elect.sync` 选出唯一线程去发「每 CTA / 每 warp 只能发一次」的指令

**适用** 整个 warp（或 warpgroup）都会走到的代码路径上要发 TMA（`cp.async.bulk.tensor.*`）、`cp.async.bulk` / `cp.reduce.async.bulk`、`mbarrier.init`、单线程协议里的 `mbarrier.arrive.expect_tx`。这些都是逐线程指令，内联 PTX / CuTe C++ 的发射函数内部没有选举——整个 warp 走到就发 32 次。
**SM90** 可用：`elect.sync` 就是 CUTLASS `cute::elect_one_sync()`（`include/cute/arch/cluster_sm90.hpp`）用的 PTX；下面的片段在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编（SASS 出 `ELECT`，只编译）。条目里 `tcgen05.*` 相关的清单是 Blackwell 专有，不适用。实测读数来自 sm_100。

## 症状
计数 / 归约结果恰好是正确值的 32 倍（或 4 倍 = 每 warp 一次）；mbarrier 的 tx 被重复 expect，相位提前翻转或永远到不了。

## 做法
```cpp
// The same PTX as CUTLASS cute::elect_one_sync() (include/cute/arch/cluster_sm90.hpp): membermask = whole warp
__device__ __forceinline__ uint32_t elect_one_sync_full() {
  uint32_t pred = 0, laneid = 0;
  asm volatile(
      "{\n"
      ".reg .b32 %%rx;\n"
      ".reg .pred %%px;\n"
      "     elect.sync %%rx|%%px, %2;\n"
      "@%%px mov.s32 %1, 1;\n"
      "     mov.s32 %0, %%rx;\n"
      "}\n"
      : "+r"(laneid), "+r"(pred)
      : "r"(0xFFFFFFFFu));
  return pred;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}

__global__ void k(int* out, int value) {
  __shared__ __align__(8) uint64_t bar;
  __shared__ int payload;
  const int warp = threadIdx.x / 32;
  // only one thread in the whole CTA: warp-uniform outer predicate + elect. && short-circuits, only warp 0 executes elect.sync
  if (warp == 0 && elect_one_sync_full()) mbar_init(&bar, blockDim.x);
  __syncthreads();                 // a CTA sync between init and first use (CTA scope)
  if (threadIdx.x == 0) payload = value;
  /* everyone mbarrier.arrive (release) → mbarrier.try_wait.parity(…, 0) (acquire) → read payload */
}

// electing one inside a lane-divergent region: membermask is the current active set, not a hard-coded 0xFFFFFFFF
if (lane < n_active) {
  uint32_t m = __activemask();
  uint32_t leader, pred;
  asm volatile("{\n.reg .b32 %%rx;\n.reg .pred %%px;\n"
               "     elect.sync %%rx|%%px, %2;\n@%%px mov.s32 %1, 1;\n     mov.s32 %0, %%rx;\n}\n"
               : "+r"(leader), "+r"(pred) : "r"(m));       // set leader / pred to 0 first
}
```
需要指定某个 lane 时直接写 `if (lane == 0)`（普通谓词，不是选举）。

## 判据
`cuobjdump -ptx` 输出里找 `elect.sync`（SASS 里是 `ELECT`）。行为上：128 线程都调用时每 warp 选中数应为 [1, 1, 1, 1]；加 `warp == 0 &&` 后为 [1, 0, 0, 0]。

## 上游数字
没有计时认证，只有行为读数（B200，sm_100）：无选举对照 [32, 32, 32, 32]；`elect` 每 warp [1, 1, 1, 1]；`warp == 0 && elect` [1, 0, 0, 0]；四个 warp 分别 13 / 14 / 15 / 16 个活跃 lane、用 `__activemask()` 时每 warp 恰选 1 个且都在活跃集内（该机上总是最低活跃 lane，但 PTX ISA 只保证「恰好一个」）。

## 陷阱
1. 它是 warp 范围，不是 CTA 范围。「mbarrier 计数是 4 倍」的头号原因是漏了 warp 一致的外层谓词。
2. 外层谓词必须 warp 一致；全 warp 掩码的 elect 不能放进 lane 分歧区（PTX ISA 要求 membermask 里的每个线程都执行这条 `elect.sync`），分歧区里用 `__activemask()`。
3. 带 `.sync.aligned` 的整 warp 指令（条目列举里与 sm_90 相关的是 `setmaxnreg`）绝不能包在 elect 里：只放一个线程进去是未定义行为（通常挂死）。这条依据的是文档，探针没有触发。
4. `mbarrier.init` 与首次使用之间必须有同步（`init → __syncthreads() → use`）；被 cluster 内其它 CTA 使用的 barrier 还要 `fence.mbarrier_init.release.cluster` + cluster 同步（条目未认证）。没有 sm_90+ 特性宏时 `cute::elect_one_sync()` 退化成 `threadIdx.x % 32 == 0`。

来源：ForgeKernel `hw_kb/cuda/sm100/elect_one.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（5 项契约全部 PROBE PASS，探针未随发布附带）；未认证（按 PTX ISA 文档写）的部分：把整 warp `.sync.aligned` 指令包进 elect 的后果、cluster 范围 mbarrier 的初始化顺序。
