<!-- tags: elementwise, reduction, attention, fp8-quant; symptoms: reg-pressure, spill; sm90: yes; evidence: neutral; bound: compute; role: diagnostic; needs: none; h20: untested -->
# rmem_bf16_widen_transient：bf16→f32 加宽要「每次使用处现加宽」，阻止编译器合并/外提加宽而常驻 f32 副本

**适用** 线程把一行 bf16 以打包字（一个 `uint32_t` 装两个 bf16）留在寄存器里，同一份数据在两处使用（中间隔着 warp 约化），或有每轮循环都用的不变量（权重 w）。典型：RMSNorm / 归一化类。
**SM90** 可用：只用 `shl.b32` / `and.b32` / `prmt.b32` / `asm volatile`，都是通用 PTX；但 REG 与指令计数是在 sm_100 上读的，sm_90 上必须重新读。

## 症状
- `-res-usage` 的 REG 明显高于「打包数据 + 累加器」的估算，而 SASS 里的加宽指令（`SHF` / `LOP3` / `IMAD.U32`）只有「每元素一次」——说明被合并或外提了，f32 副本（N 个 f32 对 N/2 个打包字）常驻。
- 加了 `__launch_bounds__` 上限后出现 `STACK > 0` 和大量 `LDL` / `STL`（探针：STACK 160、81 条）：ptxas 选择 spill f32 副本，而不是改成重算加宽。

## 做法
加宽只要一条整数指令：低半字 `shl.b32 x, w, 16`，高半字 `and.b32 x, w, 0xffff0000`。两处使用点用**不同的 PTX 形状**（一处 `prmt`，一处 `shl`/`and`），不变量在使用处用 `asm volatile` 加宽：
```cpp
__device__ __forceinline__ float lo_a(uint32_t u) {          // shl/and shape
  uint32_t r; asm volatile("shl.b32 %0, %1, 16;" : "=r"(r) : "r"(u)); return __uint_as_float(r);
}
__device__ __forceinline__ float hi_a(uint32_t u) {
  uint32_t r; asm volatile("and.b32 %0, %1, 0xffff0000;" : "=r"(r) : "r"(u)); return __uint_as_float(r);
}
__device__ __forceinline__ float lo_p(uint32_t u) {          // prmt shape: selector 0x1044 = low half word << 16
  uint32_t r; asm volatile("prmt.b32 %0, %1, %2, 0x1044;" : "=r"(r) : "r"(u), "r"(0u)); return __uint_as_float(r);
}
__device__ __forceinline__ float hi_p(uint32_t u) {          // selector 0x3244 = high half word (= u & 0xffff0000)
  uint32_t r; asm volatile("prmt.b32 %0, %1, %2, 0x3244;" : "=r"(r) : "r"(u), "r"(0u)); return __uint_as_float(r);
}

for (int row = warp; row < rows; row += nwarps) {
  // use site 1: sum of squares -> warp butterfly reduction. Widen x in the prmt shape
  float s = 0.f;
  for (int i = 0; i < 16; ++i) { float a = lo_p(xr[i]), b = hi_p(xr[i]); s = fmaf(a, a, s); s = fmaf(b, b, s); }
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  const float rstd = rsqrtf(s * (1.0f / 1024.0f) + 1e-6f);
  // use site 2: re-widen x in the shl/and shape; the invariant w is also widened here with asm volatile
  for (int i = 0; i < 16; ++i) {
    o[2 * i]     = (lo_a(xr[i]) * lo_a(wr[i])) * rstd;
    o[2 * i + 1] = (hi_a(xr[i]) * hi_a(wr[i])) * rstd;
  }
}
```
再进一步：把不变量 w 改成每行在使用处晚加载（条目写的是 `asm volatile ld.global`，没有给出完整片段）。

## 判据
`-res-usage` 的 REG 下降且 STACK 仍为 0；SASS 加宽指令数上升（探针 88 → 120，多出 32 条 `PRMT`）说明合并确实被拆开。

## 上游数字
B200（sm_100）探针，148×128 线程、每 warp 一行、每 lane 16 个 x 字 + 16 个 w 字，REG / 全核加宽指令数：
naive（两处 C++，w 用 C++ 加宽）80 / 88；x 两处同文本 asm、w 用 C++ 80 / 88；w 改 asm volatile（x 不论 C++ 还是同文本 asm）64 / 88；再加晚加载 64 / 90；x 拆成 `prmt` + `shl`/`and`、w 循环前加载 62 / 120；**拆形状 + w 每行晚加载 48 / 120**；用运行时零 xor 来拆 55 / 138；naive + `__launch_bounds__(128, 12)` REG 40、STACK 160、81 条 `LDL`/`STL`。9 个变体数值与 naive 按位一致。
**时间收益未认证**：核时间中位数 naive 23.7、opaque 23.5、split 25.6、late 26.0、加上限版 28.9 µs（探针全部变体 22.6–28.9 µs，无显著性检验），晚加载版反而略慢。

## 陷阱
- `asm volatile` 挡不住 ptxas 合并**相同文本**的 PTX：两处同样的 `shl`/`and` 仍被合并（REG 64、加宽指令 88 与 C++ 写法一样）。只有两处形状不同才拆得开。
- 循环不变量用 C++ 写加宽会被 NVVM 外提（多 32 个常驻 f32，REG 64 → 80）。晚加载 w 只有在 x 已拆开时才省寄存器（64 → 64 对 62 → 48）；谁占着峰值就切谁，逐刀看 `-res-usage`。
- 加寄存器上限换不来重算，只换来 spill。
- 寄存器少不等于快：晚加载每行多付一次 load。只有 REG 限制了驻留线程数或造成 spill 时才值得做，并且要在同一次评测里计时对比。

来源：ForgeKernel `hw_kb/cuda/sm100/rmem_bf16_widen_transient.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（6 条契约全部 PROBE PASS，探针未随发布提供），覆盖寄存器读数的因果拆解、SASS 加宽指令计数、数值按位一致、加上限是 spill 而非重算；寄存器减少带来的时间收益未认证。
