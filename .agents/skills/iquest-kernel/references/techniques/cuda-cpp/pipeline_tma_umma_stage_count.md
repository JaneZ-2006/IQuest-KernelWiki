<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: partial; evidence: gain; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# pipeline_tma_umma_stage_count：操作数环的深度 S 该多深——加深到饱和为止，不是越深越好；以及每 CTA 的 smem 上限

**适用** S 级 mbarrier 环（`cp.async.bulk` / TMA 生产者 + 计算消费者），要决定级数，或想把 smem 腾给更大的 tile。
**SM90** 仅部分可用：认证用的是 1D `cp.async.bulk` 生产者 + 普通 load 消费者的环，这套指令 Hopper 上有；标题里的 UMMA / `tcgen05.mma` 消费侧是 Blackwell 专有且条目本身也未认证。深度曲线和 232448 B 上限是在 B200（Compute Capability 10.0）上量的，sm_90 上饱和点和上限都要重新查。

## 症状
生产者确实卡在本环的 empty 上、消费者在等 full（计时上：读写字节 / 设备时间离带宽平台还远，而环只有 1–2 级）；或者环很深、smem 占满却没变快。

## 做法
按「在途字节 ≈ 带宽 × 延迟」估深度，再把几个候选深度放在同一作业里 A/B。深度写成模板常量，所有派生量都由它算出：
```cpp
constexpr int STAGE_BYTES = 16384;
constexpr int NCONS = 128;

template <int S>
__global__ void __launch_bounds__(NCONS + 32, 1) k_stream(const int4* __restrict__ src, long long* out, int K) {
  extern __shared__ __align__(1024) unsigned char dsmem[];   // S * STAGE_BYTES 字节的操作数环
  __shared__ __align__(8) uint64_t full[S];                  // barrier 表长度跟 S 走：共 2*S 个
  __shared__ __align__(8) uint64_t empty[S];
  // ... init full(count 1) / empty(count NCONS), fence.mbarrier_init, __syncthreads ...
  // producer (1 thread): wait empty[st] (phase^1) -> arrive.expect_tx(full[st], STAGE_BYTES)
  //                      -> cp.async.bulk one whole stage -> advance (st, phase)
  // consumers (128 threads): wait full[st] (phase) -> read one whole stage -> arrive empty[st] -> advance
}

template <int S>
int launch(const int4* src, long long* out, int K, int grid) {
  const int dyn = S * STAGE_BYTES;
  cudaError_t e = cudaFuncSetAttribute(k_stream<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
  if (e != cudaSuccess) return (int)e;                        // 超过上限在这里就被拒
  k_stream<S><<<grid, NCONS + 32, dyn>>>(src, out, K);
  return (int)cudaGetLastError();
}
// 每 CTA 上限：cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)
```

## 判据
`cuobjdump -res-usage` / `cudaFuncGetAttributes().sharedSizeBytes` 读静态 smem（与动态 smem 共用同一预算）；动态 smem 超过 48 KB 必须先 `cudaFuncSetAttribute`，否则 launch 直接失败。效果只能靠同作业计时判断。

## 上游数字
B200，148 CTA ×（1 个生产者 warp + 4 个消费者 warp），每级 16 KB，每 CTA 128 级，从 DRAM 流过 310 MB，同作业 15 次中位数：
| S | 动态 smem | 时间 | 有效带宽 |
|---|---|---|---|
| 1 | 16 KB | 150.0 µs | 2069 GB/s |
| 2 | 32 KB | 86.8 µs | 3576 GB/s |
| 3 | 48 KB | 68.3 µs | 4547 GB/s |
| 4 | 64 KB | **64.0 µs** | 4852 GB/s |
| 6 | 96 KB | **63.4 µs** | 4894 GB/s |
| 8 | 128 KB | 64.2 µs | 4833 GB/s |
| 12 | 192 KB | 68.3 µs | 4545 GB/s |

每 SM 在途约 64 KB（4 级 × 16 KB）即饱和；S=12 比 S=6 慢 7.7%。上限：`cudaDevAttrMaxSharedMemoryPerBlockOptin = 232448`（B200），设 232448 接受、232449 拒绝。

## 陷阱
- 静态 smem 可能比手算的大：上游 S=12 的 kernel 只声明了 192 B 的 barrier 表，`sharedSizeBytes` 读出 1024 B。余量按读数算。
- 每个派生量（环字节、barrier 表长 2·S、smem 属性）都写成 S 的函数；一级的 `expect_tx` 字节数与 S 无关，不能跟着变。
- 两个环用两张 barrier 表。合并成一张、手切偏移，表少一格时两个环共用一个 8 字节字：数值无症状，只会间歇挂死或读到旧值。
- 相邻深度的差别（S=4/6/8 在 1.3% 内）必须在同一作业里比；1 CTA/SM 的 kernel 调浅不换来占用率，只省 smem。

来源：ForgeKernel `hw_kb/cuda/sm100/pipeline_tma_umma_stage_count.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 3 条契约全部 PROBE PASS，认证用 1D `cp.async.bulk` 生产者 + 普通 load 消费者的环，证明「深度隐藏生产者延迟」曲线和每 CTA smem 上限；tensor-map TMA + tcgen05.mma 消费侧的同一曲线、2-CTA 成对版本、具体 GEMM 的最佳深度均未认证。
