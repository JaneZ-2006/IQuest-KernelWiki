<!-- tags: elementwise, gemm, attention, fp8-quant; symptoms: slow-math; sm90: partial; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# cvt_f32x2_bf16x2_pack_into_r2t_fragment：相邻两个 f32 用一条 `cvt.rn.bf16x2.f32` 直接打成一个 32 位字

**适用** 逐元素代码的 f32 输出要以 bf16 形式进入按 32 位槽消费的寄存器组（条目列举：`stmatrix` 的源、`st.shared.v4` 的源、`tcgen05.st` 的源）。
**SM90** 仅部分可用：转换指令各代都有（条目原话），下面的 `pack_bf16x2` 和 `__floats2bfloat162_rn` 在本仓库 CUDA 12.8 `-arch=sm_90a` 下都编出一条 `F2FP.BF16.F32.PACK_AB`（只编译）；条目把它喂给 `tcgen05.st`（TMEM）的那部分是 Blackwell 专有，不适用。

## 症状
SASS 统计里 `F2FP` 条数 == 每线程元素数，并伴随同样多的 `PRMT`——这是「逐元素转换再插入半字」的退化形态。

## 做法
PTX `cvt.rn.bf16x2.f32 d, a, b`：两个 f32 进、一个 32 位字出，**`a` 进高半、`b` 进低半**。
```cpp
__device__ inline uint32_t pack_bf16x2(float lo, float hi) {     // lo -> low half (the first bf16 in memory)
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
uint32_t p[16];
#pragma unroll
for (int j = 0; j < 16; ++j)                                     // slot j = source elements (2j, 2j+1)
  p[j] = pack_bf16x2(__uint_as_float(x[2 * j]), __uint_as_float(x[2 * j + 1]));
```
不写 asm 的等价物：`__floats2bfloat162_rn(lo, hi)`（`cuda_bf16.h`，`.x` = 低半）。注意 `<cuda_bf16.h>` 是否在比赛平台的 include 白名单里未知，内联 PTX 写法不需要额外头文件。

## 判据
`cuobjdump -sass`：`F2FP.BF16.F32.PACK_AB` 条数 == 每线程元素数 / 2；打包段内 `PRMT` == 0；`LDL == STL == 0`。探针读数（每线程 32 个 f32）：`F2FP.BF16.F32.PACK_AB` 16、`PRMT` 0、`LDL` / `STL` 0。

## 上游数字
没有计时认证。sm_100 上的探针只认证了数值和 SASS 形态：2048 个打包字经 `tcgen05.st` / `ld` 往返，对主机侧 RN-even 0 处不符（非整数输入）。

## 陷阱
1. 半字顺序：要让 (src[2j], src[2j+1]) 落成（低半, 高半），asm 的源要写成 `hi, lo`。写反**不报错、不出 inf/nan**：每个字两半互换 = 相邻列两两互换，下游结果有限但错。用逐位比较来验。
2. 舍入是 RNE（`.rn`）：与主机侧 bf16 舍入「+0x7FFF + LSB 再截断」逐位一致；换成 `.rz` 才会不同。
3. 源对必须相邻且按消费者的列顺序：第 j 个 32 位列 ↔ 源元素 (2j, 2j+1)。
4. 逐元素写半字是另一份代码：先转一个 bf16 再插进半个字（`PRMT` / 移位或）在寄存器紧张时指令数翻倍；不紧张时 ptxas 可能自己配对。按 `F2FP` 条数判断，不按源码写法。

来源：ForgeKernel `hw_kb/cuda/sm100/cvt_f32x2_bf16x2_pack_into_r2t_fragment.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针重新认证（单元 `cvtpack`，`PROBE PASS max_diff=0.0`，探针未随发布附带）；架构范围写的是 sm100，覆盖的是它如何喂 `tcgen05.st` 的 32 位列。
