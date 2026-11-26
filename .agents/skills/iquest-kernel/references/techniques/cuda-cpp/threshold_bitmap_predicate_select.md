<!-- tags: attention, gather-select, elementwise; symptoms: slow-math; sm90: yes; evidence: gain; bound: compute; role: technique; needs: none; h20: untested -->
# threshold_bitmap_predicate_select：连续列区间的掩码用「两字阈值位图 + 每列位测试」，逐列的整数比较变成 `R2P` + 谓词 `FSEL`

**适用** 每线程持有一组固定的列（列号是编译期常量 `c = 0..K-1`），有效列是一个连续区间 `base + c >= thr`（因果掩码、长度掩码之类），该段受发射数限制而不是受访存或 `MUFU` 限制。
**SM90** 可用：`max.s32` / `min.s32` / `shl.b32` 是通用 PTX，`R2P` 由编译器自己合成。本地 CUDA 12.8 `-arch=sm_90a` 仅编译复核一个 64 列的同形状 kernel：比较写法 `ISETP` 64、`VIADD` 63、`R2P` 0；位图写法 `R2P` 8、`ISETP` 4、`FSEL` 64。计时数字来自 sm_100。

## 症状
SASS 每列一条 `ISETP` + 一条 `FSEL`（K 列时 `ISETP ≈ K`），外加每列一条 `VIADD` / `IADD3`（算 `base + c`）。掩码形状是**一个**连续区间（下界或上界），不是任意位模式。

## 做法
每拍算一次阈值位图 `ones_from(t)`（`t = thr - base`，每 32 列一个字），每列只做位测试：
```cpp
// A PTX shl.b32 shift amount >= 32 clamps to 32 (result 0); a negative t must first be clamped to 0.
__device__ __forceinline__ uint32_t ones_from(int t) {   // bits >= t set
  uint32_t w;
  asm("{\n\t.reg .s32 tl;\n\t.reg .b32 ones;\n\t"
      "max.s32 tl, %1, 0;\n\t"
      "min.s32 tl, tl, 32;\n\t"
      "mov.b32 ones, -1;\n\t"
      "shl.b32 %0, ones, tl;\n\t}"
      : "=r"(w) : "r"(t));
  return w;
}

// once per beat: a two-word bitmap covers 64 columns
const int t = thr - base;                  // column c valid <=> c >= t
const uint32_t w0 = ones_from(t), w1 = ones_from(t - 32);
#pragma unroll
for (int c = 0; c < 64; ++c) {
  const uint32_t w = (c < 32) ? w0 : w1;   // c is a compile-time constant: the word is selected at compile time
  y[c] = (w & (1u << (c & 31))) ? s[c] : PARK;   // a plain C++ bit test is enough: gives R2P + predicated FSEL
}
```
有了位图之后普通 C++ 位测试就够，逐列内联 `and` / `setp` / `selp` 没有额外收益；真正值得手写的只有建位图这一步。

## 判据
`cuobjdump -sass`：出现 `R2P`（64 列时 8 条），`ISETP` 从约 K 降到个位数，逐列的 `VIADD` 消失，`FSEL` 仍是每列一条；没有 `LDL` / `STL`。数 `BRA` 时排除 `EXIT` 之后的自跳。

## 上游数字
B200（sm_100）探针，64 列 / 线程，每列 select 后跟 `FFMA` + `FMNMX`、无 `MUFU`，296 个 CTA × 256 线程；`R2P` / `ISETP` / `VIADD` / `FSEL` / 总指令 / 相对时间：
- C++ 比较 `(base + c >= thr) ? s : PARK`：0 / 65 / 59 / 64 / 499 / 1.000
- 位图 + C++ 位测试三目：8 / 3 / 1 / 64 / 396 / 快 1.461 倍
- 位图 + 逐列内联 asm：8 / 1 / 1 / 64 / 396 / 1.461 倍
- 用显式 C++ 钳位建位图 + 三目：8 / 7 / 2 / 64 / 403 / 1.388 倍
各写法 77–80 个寄存器。受 `MUFU` 限制时（每列一次 `ex2`）比值从 1.461 降到 1.067。

## 陷阱
- 不要用 C++ `~0u << t` 直接建位图：`t >= 32` 或 `t < 0` 是未定义行为。用上面的 PTX，或显式钳位 `t >= 32 ? 0u : (t <= 0 ? ~0u : ~0u << t)`（也出 `R2P`，但多 4 条 `SEL` 和几条 `ISETP` / `P2R`）。
- 位测试写成 `w & (1u << c)`（常量掩码），不要写 `w >> c` 再 `& 1`，那样多一次移位。
- 列号必须相对线程自己的 base（编译期常量）；写成 `base + c` 参与运算，逐列整数加法又回来了。
- 阈值是编译期常量时整个掩码被常量折叠、没有 `R2P`，这是好事不是退化。收益只在该段受发射数限制时出现。

来源：ForgeKernel `hw_kb/cuda/sm100/threshold_bitmap_predicate_select.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（6 条契约全部 PROBE PASS，探针未随发布提供）；计时只在该探针的发射受限配置下取得。
