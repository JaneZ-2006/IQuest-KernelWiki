<!-- tags: any; symptoms: smem-conflict, load-sink; sm90: yes; evidence: gain; bound: memory, compute; role: technique; needs: none; h20: untested -->
# smem_shared_window_lds_addressing：动态共享内存的基址不要经 `uintptr_t` 对齐，否则读写退化成通用寻址 `LD.E` / `ST.E`

**适用** 用 `extern __shared__` 动态共享内存、手工对齐基址后再切出若干子区域（索引表、`float4` 缓冲）的任何 kernel。
**SM90** 可用：条目注明机制与架构无关；本地用 CUDA 12.8 `-arch=sm_90a` 仅编译复核，反模式得到 `LD.E` ×2、`ST.E`、`ST.E.128`，写法 A / B 得到 `LDS` ×2、`STS`、`STS.128`。

## 症状
- SASS 里有 `LD.E` / `LD.E.64` / `LD.E.128` / `ST.E*`，地址来自从 `extern __shared__` 数组派生的指针。（真正的全局读是 `LDG.E*`；不带 G 的 `LD.E*` 是通用寻址。）
- 源码里有：`T* base = (T*)(((uintptr_t)dyn + A - 1) & ~(uintptr_t)(A - 1));`

原理：编译器只有能把指针的**定义链**全程（指针运算）追回到 `__shared__` 变量时才推断出 shared 状态空间；经过一次 `uintptr_t` 整数运算，链就断了，由它派生的所有指针只能发通用 `LD` / `ST`。

## 做法
```cpp
#include <stdint.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) {      // 32-bit shared address
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Anti-pattern: integer rounding -> every read/write derived from base is LD.E / LD.E.128 / ST.E
  extern __shared__ uint8_t dyn_a[];
  uint8_t* base = reinterpret_cast<uint8_t*>(
      (reinterpret_cast<uintptr_t>(dyn_a) + (ALIGN - 1)) & ~uintptr_t(ALIGN - 1));

// Spelling A: compute the alignment from the 32-bit shared address, but add it to the original pointer
  extern __shared__ uint8_t dyn_b[];
  uint8_t* base = dyn_b + ((ALIGN - (smem_u32(dyn_b) & (ALIGN - 1))) & (ALIGN - 1));
  int*    T = reinterpret_cast<int*>(base);               // T[runtime_i] -> LDS
  float4* F = reinterpret_cast<float4*>(base + F_OFF);    // F[j]         -> LDS.128 (F_OFF a multiple of 16)

// Spelling B: declare the alignment directly, no runtime rounding at all
  extern __shared__ __align__(ALIGN) uint8_t dyn_c[];
  int* T = reinterpret_cast<int*>(dyn_c);                 // -> LDS

// Spelling C: already have the 32-bit shared address -> issue ld.shared / st.shared directly
__device__ __forceinline__ int ld_shared_b32(uint32_t a) {
  int v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ float4 ld_shared_v4f32(uint32_t a) {     // a must be 16 B aligned
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_shared_b32(uint32_t a, int v) {
  asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory");
}
```

## 判据
`cuobjdump -sass`，按 kernel 数读写指令：带这段代码的 kernel 里通用读 `LD` / `LD.E*` 为 0、`LDS*` / `LDS.128` > 0；`ST.E*` 相应变成 `STS*`。

## 上游数字
B200（sm_100，SM 时钟锁 1500 MHz）探针，256 线程 1 个 CTA：反模式 `genLD=9 genST=8 LDS=1 LDS128=0 STS=1`（剩下的 1 条是静态数组）；写法 A / B / C 都是 `genLD=0 genST=0 LDS=10 LDS128=1 STS=9`；四种写法数值一致。单 lane 指针追逐每跳：通用 `LD.E` 32.0 周期，`LDS` 29.0 周期。
真实 kernel 里只改这一行基址（反模式 → 写法 A）：同一 job 交替测，3 个输入形状快 6.65% / 6.72% / 4.19%（合计 +5.85%，噪声 0.5–0.9%）；跨 job 整核 0.0365 → 0.0342 / 0.0343 ms。整核收益远大于单跳 3 周期的差，来源探针没有隔离（条目的推测：通用读的等待记在 long scoreboard 上，有全局访存流量时等得更久，未测试）。

## 陷阱
- 断点只有整数运算，指针之间的 `reinterpret_cast` 不断链。一处坏基址污染**所有**派生子区域，改这一处就全好。
- 静态 `__shared__` 数组不受影响，所以 SASS 里「有 `LDS`」不能证明动态区修好了；要看动态区那几处读（例如 `LD.E.128` 是否变成 `LDS.128`）。
- `smem_u32()` 在任何写法下都对，所以 `ldmatrix` / `cp.async` / TMA / mbarrier 这类本来就拿 32 位地址的指令不受反模式影响，只有 C++ 解引用（`p[i]`、`*p`）受影响。写法 B 是否真的对齐，运行时读一次 `smem_u32(dyn) & (ALIGN-1)` 确认。
- 写法 C 的 asm 带 `"memory"` clobber，仍需要常规的 `__syncthreads()` / `__syncwarp()`；`ld.shared.v4` 的地址必须 16 B 对齐。派生指针经过非内联函数参数、或存进 smem / 局部数组再取回时推断是否还成立——未测试，遇到就看 SASS 或改用写法 C。

来源：ForgeKernel `hw_kb/cuda/sm100/smem_shared_window_lds_addressing.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（数值 + 两条 SASS 契约全部 PROBE PASS，探针未随发布提供）；架构范围写的是 sm100，机制本身与架构无关。
