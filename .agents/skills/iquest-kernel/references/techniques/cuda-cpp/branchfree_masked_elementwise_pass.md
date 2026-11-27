<!-- tags: elementwise, attention, any; symptoms: smem-conflict, sync-stall, slow-math; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# branchfree_masked_elementwise_pass：带 mask 的逐元素段——smem 标量读移到条件外、对乘积做 select、只依赖标量的因子链写在等待之前

**适用** 对寄存器里的一段元素算 `y_e = mask(r,e) ? phi(r,e) * x_e : 0`，`phi` 只依赖 smem 里的行/列标量（如 `ex2(rowA[r] + colA[e]) * colB[e]`）；第三条杠杆只在该段前面有 mbarrier 等待时才有。
**SM90** 可用：前两条是纯 C++ 写法；`mbarrier.try_wait` 和 `ex2.approx` 在 sm_90 上也有。条目的 SASS 计数和计时是在 sm_100 上读的，sm_90 上要重读。条目里提到的 `tcgen05.ld`（TMEM 读出）不适用，条目自己也没有认证那一部分。

## 症状
- 逐元素 mask 段里同一个列标量每个元素读一次，SASS 里几十条标量 `LDS`。
- 该段紧跟 mbarrier 等待、周期由生产者节拍决定，段内有一串不依赖被等待数据的 `MUFU.EX2`。

## 做法
1. smem 标量**无条件读**，三目运算符放在乘积上：nvcc 会把相邻列的读合并成 `LDS.128`（对齐可证明时普通下标即可，显式 `float4` 也行）。
2. select **乘积**而不是指数：被 mask 的元素即使 `x_e` 是 inf / NaN 也精确为 0。
3. 只依赖标量的链（LDS → FADD → `ex2` → FMUL）在源码里写到等待循环之前。这只是「请求」，见陷阱 1。

```cpp
__device__ __forceinline__ float ex2_approx(float x) {
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ void mbar_wait_try(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\nWAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WAIT_%=;\n\t}"
               :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity) : "memory");
}

__shared__ __align__(16) float colA[32], colB[32];
float ph[32];
const float ra = rowA[r];
#pragma unroll
for (int q = 0; q < 8; ++q) {                                    // before the wait: depends only on scalars
  const float4 a = reinterpret_cast<const float4*>(colA)[q];     // LDS.128
  const float4 b = reinterpret_cast<const float4*>(colB)[q];
  ph[4*q+0] = ex2_approx(ra + a.x) * b.x;  ph[4*q+1] = ex2_approx(ra + a.y) * b.y;
  ph[4*q+2] = ex2_approx(ra + a.z) * b.z;  ph[4*q+3] = ex2_approx(ra + a.w) * b.w;
}
mbar_wait_try(&full_bar, it & 1);
const float g = gslot;                                            // the awaited data
#pragma unroll
for (int e = 0; e < 32; ++e)
  acc[e] += (((e + it) & 31) <= (r & 31)) ? ph[e] * x[e] * g : 0.f;   // select the product -> FSEL
```

## 判据
`cuobjdump -sass`：32 个元素应有 `FSEL=32`；`LDS` 从 97 条（全标量，if 写法）降到 18 条，其中 16 条 `LDS.128`。提前量按 SASS 里第一条 `TRYWAIT` 之前实际有几条 `MUFU.EX2` 来验收，不能从源码位置推断。

## 上游数字
B200（sm_100）：
- 逐元素 `if` 在 CUDA 下并不产生分支：if 写法和三种 select 写法的 `BRA` / `BSSY` 都是 11 / 1（全在元素循环外），nvcc 把条件体整体谓词化了（if 写法 273 条谓词化指令）。贵在读合并不了。
- 3 个消费者 warpgroup、无节拍控制（发射受限）：t(if)/t(select) = 1.114。
- 提前：1 个消费者 warpgroup、生产者节拍 200 ns，t(不提前)/t(提前) = 1.081（684 → 632 ns/拍）；无节拍控制、该段自身是瓶颈时反而是 0.949。

## 陷阱
1. 「写在等待之前」只是请求：PTX 里 32/32 条 `ex2` 都在 `mbarrier.try_wait` 之前，但 SASS 里只有 18 条留在第一条 `TRYWAIT` 之前，另外 14 条被 ptxas 排到等待循环之后；把 `ex2` 写成 `asm volatile` 也是 18 条（volatile 只约束前端）。
2. 该段自身是瓶颈（不是等待主导）时不要提前：提前的值要跨等待存活，多占寄存器。
3. 只提前**已被更早的同步保护**的工作（这里的标量在 kernel 开头写入并跟了 `__syncthreads`）；被等待的数据（`gslot`）必须在等待之后读。
4. `float4` 读需要 16 字节对齐（`__align__(16)`），否则非法地址或读错。

来源：ForgeKernel `hw_kb/cuda/sm100/branchfree_masked_elementwise_pass.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（7 项契约全部 PROBE PASS，探针未随发布附带）；片段在寄存器里，TMEM 部分未认证。
