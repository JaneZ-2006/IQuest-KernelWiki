<!-- tags: gemm, attention; symptoms: slow-math, branch-loop, sync-stall; sm90: idea-only; evidence: mixed; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# umma_issue_chain_precomputed_desc：mbarrier 环形流水的消费循环按环深 S（或 lcm(S, P)）展开，让 stage 号、barrier 地址、phase 变成编译期常量，去掉每拍的 `% S` 除法

**适用** TMA → MMA 的操作数环（S 个槽，每槽一对 full / empty mbarrier）的消费侧 K 循环；尤其是 S 不是 2 的幂、每轮消费 P 次 load 且 S ∤ P 的情况。
**SM90** 思路可用、指令不同：条目的发射指令是 `tcgen05.mma` / `tcgen05.commit` / `tcgen05.fence`（sm_100 专有，SASS `UTCHMMA`）；「按 S / lcm 展开消除 `j % S`、`j / S`」只涉及 `mbarrier.try_wait` 和整数算术，sm_90 的环同样适用，但所有周期读数都是 sm_100 的，需在 sm_90 上重读 SASS。

## 症状

- K 循环体里，`try_wait` 之后、第一条 MMA 之前以及 MMA 之间，有 stage 基址（`IMAD` / `LEA`）、回绕（`ISETP` / `SEL`）、phase（`LOP3`）这类记账指令。
- S ∤ P 且槽号由 j 计算时：每次 load 一次常数除法，SASS 里是 `IMAD.HI.U32` + 移位 + 乘回，再加一次槽字节数乘法，都压在「full wait 返回 → MMA → commit」链上。
- 不对症：MMA 本身是瓶颈，或 full wait 占了每拍的大部分（那是喂数问题）。

## 做法

两种循环形状（`kblock` 内部在条目里是 `mbar_wait(full0 + 8 * s, (k / S) & 1)` → fence → `elect_one()` 内发 NU 条 MMA + commit `empty0 + 8 * s` → `__syncwarp()`；sm_90 上换成你自己的消费体）：

```cpp
// runtime stage
#pragma unroll 1
for (int k = 0; k < KT; ++k) kblock(k, k % S);
// unrolled by S (KT % S == 0)
for (int kr = 0; kr < KT / S; ++kr) {
#pragma unroll
  for (int s = 0; s < S; ++s) kblock(kr * S + s, s);
}
```

S ∤ P 时按 **LC = lcm(S, P) 次 load**（G = LC / P 个外层轮）为一个展开周期：周期内第 i 次 load 的槽号 `i % S` 和 phase 偏移 `(i / S) & 1` 都是编译期常量；每个周期末把 phase 基 `phb` 异或 `(LC / S) & 1`；槽的描述符 / 地址表在循环外算好，只用常量下标访问；周期数 R = KT / G 和余数 rem = KT % G 在主机上算好传入；剩下的 rem·P 次 load 用逐次守卫的展开尾部处理。骨架（条目原文，`step` 是每次 load 的消费体）：

```cpp
constexpr int gcd_c(int a, int b) { return b ? gcd_c(b, a % b) : a; }
constexpr int lcm_c(int a, int b) { return a / gcd_c(a, b) * b; }
  constexpr int LC = lcm_c(S, P), G = LC / P;
  constexpr uint32_t FLIP = (LC / S) & 1;
  uint32_t phb = 0;
#pragma unroll 1
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < LC; ++i) step(i % S, phb ^ ((i / S) & 1), r == 0 && i == 0);
    phb ^= FLIP;
  }
#pragma unroll
  for (int i = 0; i < (G - 1) * P; ++i)                    // tail: rem rounds = rem * P loads, guarded per load
    if (i < rem * P) step(i % S, phb ^ ((i / S) & 1), R == 0 && i == 0);
```

替代方案（条目提到但未在同一 probe 里比较）：用递增计数器推进 (s, ph)，`if (++s == S) { s = 0; ph ^= 1; }`，同样没有 `IMAD.HI` 且不增大代码。

## 判据

`cuobjdump -sass`：数 `try_wait`（`SYNCS.PHASECHK.TRANS64.TRYWAIT`）到第一条 MMA 的指令数、MMA 之间的指令数、`IMAD.HI`（展开后应为 0）、`R2UR` 和 `LDL` / `STL`（应为 0）。发射点数 = (LC + (G − 1)·P)·NU，先算再决定。

## 上游数字

均为 sm_100 probe 的同 job 事实记录，**没有对应的整 kernel 认证**。
- 按 S 展开（M=128, N=64, 每拍 4 条 MMA）：streaming wrap 每 k-block 周期数，runtime S=4 / S=8 为 324 / 324，展开 S=4 / S=8 为 280 / 272；resident 为 295 / 297 → 229 / 214。MMA 之间的链并没有变短，省下的周期来源未分离。
- lcm 展开（S ∤ P）：`IMAD.HI` 4 → 0，每次 load 的非等待周期 353.1 / 357.3 → 325.1 / 325.5，launch 40.38 / 29.38 → 38.69 / 27.55 µs（单次运行，无噪声底）。
- 把下一次 load 的 full wait 挪到本次 commit 之前：四个实例全部变慢（launch 慢 0.6%–3.0%）。
- 一次整 kernel 落地：设备几何平均 0.0456 ms，落在落地前三次读数（0.0442 / 0.0459 / 0.0465 ms）范围内——**未定价，不声称收益**。

## 陷阱

1. phase 基按 `(LC / S) & 1` 翻转，不是每周期翻一次；写错会从第二个周期起等错 phase（立即返回读到未落地的数据，或永远挂起）。
2. 描述符 / 地址表只能用编译期下标访问；任何运行时下标会把整张表放进栈帧（`LDL`）。
3. `KT % S != 0` 时外层只覆盖整组，余下的拍要在循环后加尾部（stage 从 0 起、phase 接续）；尾部逐次 load 守卫，不要逐轮守卫再在里面算 `i % S`。R、rem 在主机算，不要在设备上算 `KT / G`。
4. 每拍发射条数 NU 若是运行时变量，每条 MMA 前会留一个分支；NU 必须是编译期常量。S 与 P 互质时 LC = S·P，展开体积可能很大。

来源：ForgeKernel `hw_kb/cuda/sm100/umma_issue_chain_precomputed_desc.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（`PROBE PASS max_diff=0.0`，数值与 SASS 足迹；probe 未随发布包提供）；周期 / 时间只是同 job 事实记录，整 kernel 未定价、不声称收益；架构 sm_100，未在 sm_90 上认证。
