<!-- tags: attention, reduction, any; symptoms: slow-math, smem-conflict, sync-stall; sm90: yes; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# softmax_segment_ilp：具名 barrier 交接段里的三个 SASS 事实——`bar.arrive` 不是寄存器调度的栅栏、三目 max 不是 `FMNMX`、字节标志要整块读

**适用** 两组 warp 通过 `bar.arrive` / `bar.sync` 单向交接一个在寄存器里算出的统计量（如行最大值）；以及任何写 running max、或每线程从 smem 读一小串字节标志的代码。
**SM90** 可用：`bar.arrive` / `bar.sync`、`fmaxf`、`uint4` 读都是通用的。条目读数来自 sm_100a；其中 `FMNMX3`（三输入融合）是 sm_100a 的现象——本地 CUDA 12.8 `-arch=sm_90a` 仅编译复核：16 元素 `fmaxf` 链是 15 条 `FMNMX`，三目写法是 15 条 `FSETP` + 15 条 `FSEL`，字节标志是 1 条 `LDS.128` 对 16 条 `LDS.U8`。

## 症状
- running max 在 SASS 里是成对的 `FSETP` + `FSEL`，而不是 `FMNMX`。
- 线程在循环体里读自己的 16 个字节标志，SASS 是 16 条 `LDS.U8`。
- 打算「把 `bar.arrive` 提前 / 把缩放挪到 arrive 之后」来缩短对方的等待。

## 做法
```cpp
__device__ __forceinline__ float ex2_approx(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__global__ void __launch_bounds__(256, 1) handoff(const float* acc_in, const float* mold, const float* mnew,
                                                  float* acc_out, float* m_out) {
  __shared__ float mface[128];
  const int tid = threadIdx.x;
  if (tid < 128) {                                   // publishing warpgroup
    const int g = blockIdx.x * 128 + tid;
    float acc[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = acc_in[g * 64 + i];
    const float mn = mnew[g];
    const float scale = ex2_approx(mold[g] - mn);
    mface[tid] = mn;                                 // the STS must precede the arrive
    asm volatile("bar.arrive 1, 256;" ::: "memory"); // non-blocking: counts toward barrier 1's 256 arrivals
    #pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] *= scale;    // before or after the arrive: identical SASS
    #pragma unroll
    for (int i = 0; i < 64; ++i) acc_out[g * 64 + i] = acc[i];
  } else {                                           // consuming warpgroup
    asm volatile("bar.sync 1, 256;" ::: "memory");   // same id, same thread count
    m_out[blockIdx.x * 128 + tid - 128] = mface[tid - 128];  // the LDS must follow the sync
  }
}

// running max: fmaxf, not a ternary
float m = v[0];
#pragma unroll
for (int i = 1; i < 16; ++i) m = fmaxf(m, v[i]);

// 16 byte flags in one 128-bit read, then split in registers
__shared__ __align__(16) uint8_t fs[256 * 16];
const uint4 q = reinterpret_cast<const uint4*>(fs)[threadIdx.x];   // one LDS.128
const uint32_t w[4] = {q.x, q.y, q.z, q.w};
// flag c: (w[c >> 2] >> (8 * (c & 3))) & 0xff
```

## 判据
`cuobjdump -sass`：max 段是 `FMNMX`（sm_100a 上 `FMNMX3`），`FSETP` / `FSEL` 为 0；标志读是 1 条 `LDS.128`；`BAR.ARV` 与 `BAR.SYNC` 的 id 和线程数一致。

## 上游数字
B200（sm_100a）探针，只认证 SASS 形状与数值，**没有任何计时结论**：
- 64 条缩放 `FMUL` 写在 `bar.arrive` 之前或之后，两个变体 SASS 等长（234 条），`BAR.ARV` 同在第 91 条，之前都只剩 1 条 `FMUL` 和 1 条 `MUFU`，其余 63 条无论源码怎么放都排在 `BAR.ARV` 之后。
- 16 元素 running max：三目写法 `FSETP=15 FSEL=15 FMNMX=0`；`fmaxf` 写法 7 条 `FMNMX3` + 1 条 `FMNMX`。
- `__align__(16)` 数组 + `fs[t * 16 + c]`（c 为编译期常量）→ 1 条 `LDS.128`；显式 `uint4` 读 → 1 条 `LDS.128`；下标带运行时偏移 `fs[t * 16 + off + c]` → 16 条 `LDS.U8`。

## 陷阱
- `asm volatile` + `"memory"` 只约束访存和其它 volatile asm 的顺序，不约束纯寄存器运算：挪 `arrive` 的源码位置是零杠杆。要缩短对方等待，只能减少该段的总工作量 / 访存次数 / 依赖跳数。
- barrier 真正保证的顺序是「`STS` 在 `bar.arrive` 之前、`LDS` 在 `bar.sync` 之后」；两侧 id 和线程数必须相同（线程数是双方参与线程之和，32 的倍数），不匹配就是静默挂死或提前放行。
- 三目与 `fmaxf` 的 NaN / 带符号零语义不同，编译器不会互换（条目说即使开了 `--use_fast_math` 也一样）；`fmaxf` 返回非 NaN 的操作数。
- 基址算术里混入编译器证明不了 16 字节对齐的量时，自己写 `uint4` 读，并自己保证对齐，否则是非法地址或读错。

来源：ForgeKernel `hw_kb/cuda/sm100/softmax_segment_ilp.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（5 条契约全部 PROBE PASS，探针未随发布提供）；只认证 SASS 形状和数值，没有任何计时结论。
