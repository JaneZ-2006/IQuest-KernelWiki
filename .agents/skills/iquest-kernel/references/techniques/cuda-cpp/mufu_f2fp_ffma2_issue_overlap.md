<!-- tags: elementwise, attention, fp8-quant; symptoms: slow-math; sm90: partial; evidence: neutral; bound: compute; role: diagnostic; needs: none; h20: untested -->
# mufu_f2fp_ffma2_issue_overlap：`MUFU.EX2`、`F2FP` 打包、`FFMA2` 三类指令每条占多少发射周期、依赖延迟多长、两两混发是否互相挤占——只是账本，不是杠杆

**适用** 逐元素 exp2（softmax / sigmoid 类）后接 bf16x2 打包的段，想估「段下限 = MUFU 条数 × 每条周期」是否成立。
**SM90** 仅部分可用：`ex2.approx.ftz.f32`（`MUFU.EX2`）和 `cvt.rn.bf16x2.f32`（`F2FP.BF16.F32.PACK_AB`）在 sm_90a 上能汇编（本地 CUDA 12.8 编译验证，SASS 出现这两条）；`fma.rn.ftz.f32x2`（`FFMA2`）ptxas 报 `requires .target sm_100 or higher`，不可用。所有周期数是 B200（sm_100）上量的，sm_90 上要重量。

## 症状
exp2 段的忙时远超「`MUFU.EX2` 条数 × 每条周期」；或者想把 `F2FP` 打包挪走 / 换成整数写法来「给 MUFU 让 pipe」。

## 做法
用条目里的周期按 SASS 直方图逐类相乘估下限，不要只数 MUFU（单 warp/SMSP 时循环开销、`MOV`、`IMAD.MOV` 每条都占一个发射槽）。被测写法：
```cpp
__device__ __forceinline__ float ex2a(float x) {                  // MUFU.EX2
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ uint32_t cvt_pk(float hi, float lo) {  // F2FP.BF16.F32.PACK_AB；第一个源进高半
  uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
```
量法（上游微基准）：1 个 CTA，`blockDim = 128` → 每 SMSP 1 个 warp，`256` → 2 个；每次迭代 16 条相互独立的链量发射，或把下标钉成 0 做一条长 16 的依赖链量延迟；用 `clock64()` 夹住循环（SASS：`CS2R Rx, SR_CLOCKLO`）。
overlap = (T_a + T_b − T_ab) / (T_a + T_b − max(T_a, T_b))：0 = 相加，1 = 完全并行。

## 判据
`cuobjdump -sass`：两次 `SR_CLOCK` 读之间的循环体里，目标指令条数 == 链数 × 每次迭代条数，没有 `STL` / `LDL`。按自己的 SASS 数，不要假设每条 MUFU 都带一条 `FADD`。

## 上游数字
B200，SM 时钟锁 1500 MHz，cycles/迭代（每类 16 条），7 次 launch 中位数，1 个 CTA。
| 类 | 1 warp/SMSP 发射 | 2 warp/SMSP 发射（每 warp） | 依赖链延迟 |
|---|---|---|---|
| `MUFU.EX2`（含取负的 `FADD.FTZ`） | 154.4（9.65/条） | 276.0（17.25/条） | 23.03 / 跳 |
| `F2FP.BF16.F32.PACK_AB` | 42.5（2.65/条） | 64.2（4.01/条） | 4.47 / 跳 |
| `FFMA2`（含搬移；sm_90 无此指令） | 61.6（3.85/条） | 102.6（6.41/条） | 4.47 / 跳 |

混发：MUFU + F2FP 实测 155.4（两者之和 196.9）→ overlap **0.98**（两种驻留都是），即打包不占 MUFU 的 pipe；F2FP + FFMA2 overlap 0.38 / 0.63。2 : 1 : 1 混合段 156.4 vs 只有 MUFU 154.4。pipe 归属是对 overlap 的解释，未用 NCU 认证。**没有整核测量**；上游按这本账在真实 kernel 里做的改动同作业都不更快：把 `F2FP` 打包换成整数 ALU 写法慢 2.46%–21.68%，段内改发射顺序等八个变体 +0.48%–+2.24%。

## 陷阱
- 上游 MUFU 读数是「`FADD.FTZ` + `MUFU.EX2`」一对：写法对输入取负，循环体 39 条 = 16 MUFU + 16 FADD + 7 循环开销。输入不取负时没有这条 FADD（推断，未单独隔离）。
- 依赖链延迟与驻留 warp 数无关（23.03 / 4.47）；2 warp/SMSP 时每个 warp 看到的单类周期变成 1.5–1.8×（MUFU 1.79×，F2FP 1.51×）。
- `clock64` 量的是本 warp 看到的周期：只有 1 个 CTA、128 线程才保证每 SMSP 一个 warp。
- `cvt.rn.bf16x2.f32`：subnormal 输入不被冲成 0，RN 舍入后与 torch 的 bf16 转换逐位相同（如 `0x00018000` → bf16 `0x0002`）；任何 NaN 输入输出规范 NaN `0x7FFF`。

来源：ForgeKernel `hw_kb/cuda/sm100/mufu_f2fp_ffma2_issue_overlap.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 探针认证（B0 / N1 / N2 / T1 / S1 全部 PASS），认证的是数值、循环体 SASS 和各周期读数；pipe 归属和任何整核收益未认证。
