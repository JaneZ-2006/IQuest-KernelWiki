<!-- tags: reduction, elementwise, any; symptoms: none; sm90: idea-only; evidence: mixed; bound: any; role: method; needs: none; h20: untested -->
# reg_chain_latency_vs_issue：线程内寄存器归约链，拆多累加器之前先算账——是「依赖深度 × 延迟」受限，还是「指令条数 ÷ 发射速率」受限

**适用** 「落位 → 平方 / 乘加 → 线程内归约成一个标量 → `SHFL`」这类寄存器链，想用多累加器或平衡树缩短它。
**SM90** 思路可用、指令不同：条目里真正有效的杠杆 `fma.rn.f32.bf16`（`FHFMA`）和 packed `fma/mul/add.rn.f32x2`（`FFMA2` / `FMUL2` / `FADD2`）都要 sm_100，sm_90 上没有；可用的是「先算账」的判断法、标量链的读数和计时循环的写法。所有周期是 B200（sm_100）上的读数，sm_90 上要重量。

## 症状
静态或跟踪 profile 里没有直接特征。源码特征：线程内一条串行 `A = fma(x, x, A)` 链，或者已经拆成 k 个累加器 / 平衡树但没变快。

## 做法
链的周期由两项里**较大**的一项决定：
- 依赖深度 × 单次依赖延迟（latency-bound）：串行链深度 N，拆成 k 个累加器是 `N/k + log2(k)`；
- 本 SMSP 上所有 warp 在这一段的指令总数 ÷ 发射速率（issue-bound）：每个 SMSP 每周期最多发一条 warp 指令，展宽（`LOP3` / `SHF`）、FP、尾部树、`MOV` 都占发射槽。

拆累加器只降第一项，并且**增加**指令（每多一个累加器尾部树多一条加法）。先比较「深度 × 依赖延迟」和「本 SMSP 驻留 warp 数 × 该段 SASS 指令数」；后者更大就是 issue-bound，该做的是**砍指令**而不是降深度。方向随形状变，不要默认拆，在同一作业里量。

计时循环骨架（条目原文，整个循环放在**一个** asm 块里）：
```cpp
//   asm volatile("{\n .reg .b32 sb, tt, cnt;\n .reg .pred q;\n"
//                "mov.u64 %t0, %%clock64;\n mov.u32 cnt, 0;\n"
//                "RC_LOOP:\n .pragma \"nounroll\";\n"
//                "  ...chain body, result lands in sres...\n"
//                "  mov.b32 sb, sres;\n and.b32 tt, sb, %z;\n xor.b32 %w0, %w0, tt; ...(each input word)\n"
//                "  add.u32 cnt, cnt, 1;\n setp.lt.u32 q, cnt, %reps;\n @q bra RC_LOOP;\n"
//                "mov.u64 %t1, %%clock64;\n}\n" : ...);
```
（骨架里的 `%t0`、`%z` 等是占位，不是可直接编译的操作数；未编译验证。）

## 判据
`cuobjdump -sass` 数该段指令（含展宽和 `MOV`），`LDL` / `STL` 必须为 0；`cuobjdump -res-usage` 看寄存器数是否因多累加器上涨（上游 26 → 30 / 40）。

## 上游数字
B200，1 个 CTA，每轮 16 个 bf16x2 字 = 32 个元素，cycles/轮，每 SMSP 1 / 2 / 4 / 8 个 warp；同作业 5 次 launch 中位数，**无显著性检验，只看方向**：
| 变体 | 1 | 2 | 4 | 8 | 寄存器 |
|---|---|---|---|---|---|
| 标量串行（31 条 `FFMA`） | 179 | 209 | 358 | 644 | 26 |
| 标量 8 累加器 | 162 | 223 | 395 | 683 | 30 |
| packed 串行（sm_100） | 137 | 202 | 370 | 713 | 28 |
| packed 8 累加器（sm_100） | 146 | 217 | 384 | 678 | 40 |
| packed 全树（sm_100） | 159 | 236 | 411 | 741 | 40 |
| 混合精度 `FHFMA` 8 累加器（sm_100） | **97** | **149** | **285** | **510** | 30 |

标量链：8 累加器只在 1 warp/SMSP 时更快（162 vs 179），2 个及以上 warp 驻留时反而更慢。砍指令的收益（混合精度省掉每字两条展宽，97 vs 137）远大于降深度。

## 陷阱
- nvcc 不会自动把两条独立 fp32 链打包成 packed 指令（上游 `-O3 --use_fast_math -arch=sm_100a` 下 32 条 `FFMA`、0 条 `FFMA2`）；ptxas 不对带 `.rn` 的 mul + add 做重结合或收缩，想要融合乘加就直接写 `fma`。
- 计时：用 C 层两次 `clock64()` 夹一条短链，ptxas 会把读时钟和无关 ALU 指令重排；没有轮间反馈（`bits(s) & z`，z 是运行期传入的 0），不同轮的独立部分会被提出或重叠，量到的是吞吐而不是这条链。
- 内联 asm 里读特殊寄存器要写 `%%clock64`；块内 label 放进 `{ }` 作用域。
- 多累加器会涨寄存器数，注意别跨过驻留线程数的寄存器档位。

来源：ForgeKernel `hw_kb/cuda/sm100/reg_chain_latency_vs_issue.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 3 条契约全部 PROBE PASS，认证的是数值（8 个变体对 fp64 参考）和 SASS 计数；周期表是同作业事实读数，没有显著性检验。
