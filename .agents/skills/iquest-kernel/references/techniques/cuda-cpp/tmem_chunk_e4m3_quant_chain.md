<!-- tags: fp8-quant, gemm; symptoms: slow-math, branch-loop, load-sink; sm90: partial; evidence: mixed; bound: memory, compute; role: technique; needs: tensor-core; h20: untested -->
# tmem_chunk_e4m3_quant_chain：分块「amax → UE8M0 scale 字节 → e4m3 打包 → 宽写」链里，用三条整数指令代替 `div.rn.f32` 算 scale，让整段变成无分支直线代码

**适用** 每 32 个 f32 一块做 FP8（e4m3）量化、每块一个 2 的幂 scale 字节（UE8M0）的 epilogue；FP8 量化类算子。
**SM90** 仅部分可用：整数 scale 公式和 `cvt.rn.satfinite.e4m3x2.f32` 在 sm_90a 下可汇编（本地 CUDA 12.8 编译验证，SASS 为 `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C`）；条目里的 `tcgen05.ld` 读回（TMEM）和 `st.global.v8.b32`（256-bit 写）是 sm_100 专有，sm_90a 上 ptxas 报 `Vector type too large, exceeds 128 bit limit`。

## 症状

- SASS 里每块出现一组 `MUFU.RCP … FCHK … BRA`，或一条到除法子程序的 `CALL`。
- 想让下一块的 load 落在本块算术下面，却发现 SASS 被除法切成每块一段（ptxas 只在基本块内调度）。

## 做法

两个事实：(1) `div.rn.f32` 不是一条指令，而是 `MUFU.RCP` + Newton 迭代 + `FCHK` 检查 + 到慢路径子程序的条件分支（`CALL`）；(2)「÷448 再向上取到 2 的幂」有精确的无除法等价式：448 = 1.75 · 2⁸，设 `b` 为 `amax` 的位模式，`e = ((b + 0x1FFFFF) >> 23) − 8`，再钳到 `[0, 254]`；逆 scale `2^(127−e)` 的位模式是 `(254 − e) << 23`。在 `amax/448` 为规格化 f32 的定义域内，它与「`div.rn`、取指数、尾数非零则 +1」逐位相同。

```cpp
__device__ __forceinline__ uint32_t ue8m0_int(float amax, float* inv) {    // no division
  int e = (int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8;            // 448 = 1.75 * 2^8
  e = e < 0 ? 0 : (e > 254 ? 254 : e);
  *inv = __uint_as_float((uint32_t)(254 - e) << 23);                        // 2^(127-e)
  return (uint32_t)e;
}
__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {           // lo -> low byte
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
// per chunk (x[0..31] 为本块 32 个 f32 的位模式):
float amax = 0.f;
for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(__uint_as_float(x[j])));
float inv; const uint32_t e = ue8m0_int(amax, &inv);
uint32_t w[8];
for (int j = 0; j < 8; ++j)
  w[j] = e4m3x2(__uint_as_float(x[4*j]) * inv, __uint_as_float(x[4*j+1]) * inv)
       | ((uint32_t)e4m3x2(__uint_as_float(x[4*j+2]) * inv, __uint_as_float(x[4*j+3]) * inv) << 16);
sf[row * 4 + c] = (uint8_t)e;
```

条目原文的写出是 `st.global.v8.b32 [%0], {%1, …, %8};`（sm_100）。sm_90 上的替代（非条目原文，已在 sm_90a 下编译，得到 2 条 `STG.E.128`）：

```cpp
uint4* o = (uint4*)(q + row * 128 + c * 32);
o[0] = make_uint4(w[0], w[1], w[2], w[3]);
o[1] = make_uint4(w[4], w[5], w[6], w[7]);
```

这个公式实现的是「最小的 `s = 2^(e-127)` 使 `amax / s <= 448`」；题面的 scale 定义若不同（非 2 的幂、不同舍入），不能照搬。

## 判据

`cuobjdump -sass`：`FCHK` 0、没有到除法子程序的 `CALL`、没有 `MUFU.RCP`；每块 16 条 `F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C`（本地 sm_90a 编译读数）。payload 和 scale 字节要对主机参考逐位比对，边界块必须包含 amax = 0、恰为 448·2^k、略高和略低于它。

## 上游数字

sm_100 probe，`div` / `int` / `intpf` 三个变体均 `PROBE PASS max_diff=0.0`（16384 payload 字节、512 scale 字节、0 不匹配）。SASS：除法版 `FCHK` 4，比整数版多 4 条 `CALL`；整数版 `FCHK` 0。玩具计时（4 块，`%clock64`）：除法 1363–1435、整数 752–784、提前发下一块读回 767–827 周期——提前发并不更快（ptxas 已自行把下一块读回前移）。只是 probe 读数，没有整 kernel 计时认证。

## 陷阱

1. `cvt.rn.satfinite.e4m3x2.f32 d, a, b`：**a 进高字节**；写反会交换相邻元素，结果有限但错误。
2. `.satfinite` 不能去掉：没有它，|x·inv| 舍入超过 448 时产生 NaN；有它则钳到 ±448。
3. amax = 0 的块：整数公式给出 e = 0（下界钳位），payload 全 0，与除法写法一致。
4. 宽写要求对齐（条目：`st.global.v8.b32` 需 32 B 对齐；换成 128-bit 写时需 16 B 对齐）。

来源：ForgeKernel `hw_kb/cuda/sm100/tmem_chunk_e4m3_quant_chain.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（probe 未随发布包提供），架构范围 sm100；提前发读回不是已证明的加速手段，计时只是事实记录；未在 sm_90 上认证。
