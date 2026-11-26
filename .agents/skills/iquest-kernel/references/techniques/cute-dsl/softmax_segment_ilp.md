<!-- tags: attention, reduction, elementwise; symptoms: slow-math, smem-conflict, sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# softmax_segment_ilp：行最大/行求和这类逐元素段里，哪些改写真能改变 SASS 和耗时（`fmax`、宽字读标志），哪些白改

**适用** 在线 softmax / 行统计量（行 max、行和）的寄存器段，尤其是两组 warp 经 named barrier 单向交接行统计量的串行链；单组也适用其中的指令类结论。
**SM90** 可用：`max.f32` → `FMNMX`、`bar.arrive` / `bar.sync` 都是通用 PTX，条目在 sm90 树上 GPU 认证。

## 症状
- 行最大值写成运行时 `if v > m: m = v`：SASS 每一跳是一对 `FSETP` + `FSEL`（不是分支，也不是 `FMNMX`）。
- 循环体里 ≥ 16 条 `LDS`（逐字节读标志/掩码 `LDS.U8`）。
- 等待方卡在 barrier 上，等的不是 MMA 也不是数据供给，而是对端的逐元素段。

## 做法
1. **max 用 `fmax`**，一跳一条 `FMNMX`。条目的 DSL 写法与 PTX 逃生口：

```python
fmax = cute.arch.fmax                      # -> max.f32 -> FMNMX
# 没有内建时：
"max.f32 $0, $1, $2;", "=f,f,f"
```

CUDA C++ 对应物（非条目原文；CUDA 12.8 `-arch=sm_90a` 编译核对：`fmaxf` 链 15 跳 = 15 条 `FMNMX`，`if (v > m) m = v` 链 = 15 对 `FSETP.GT.AND` + `FSEL`）：

```cpp
for (int c = 1; c < 16; ++c) m = fmaxf(m, s[c]);
// 或内联 PTX
asm("max.f32 %0, %1, %2;" : "=f"(m) : "f"(a), "f"(b));
```

2. **标志按宽字读再抽位**，削减 MIO（共享内存访问）条数。条目写法：

```python
sF32 = cute.recast_tensor(sFlags, cutlass.Int32)          # 32-bit view of the same smem range
w = [sF32[fbase // 4 + k] for k in range(4)]              # 16 bytes = 4 words (the compiler fuses them into LDS.128)
fl = [((w[c // 4] >> (8 * (c % 4))) & 1).to(cutlass.Float32) for c in range(16)]
```

抽出的位应直接当谓词做 select（`FSEL`），不要 `.to(Float32)` 再乘——那是每列一条 `I2F`（与 `MUFU.EX2` 同一吞吐档）。

3. **不要做的三件事**（实测无效或变慢）：在源码里把 `arrive` 提前/推后；手工把两行的约化交错；把串行 max/sum 链改成树或 4 路部分和。原因：`bar.arrive` 只约束共享内存访问的先后，对纯寄存器运算不是调度栅栏；同一基本块内的指令顺序归 ptxas。

## 判据
- 循环体 `LDS` 条数：宽字读后 ≤ 6（条目探针 17 → 2）。
- `FSETP`/`FSEL` 对消失、`FMNMX` 出现；循环体除回边外没有 `BRA`/`BSSY`。
- `LDL == STL == 0`。
- 不要用「`SHFL` 到 `BAR.ARV` 之间有几条 `FMUL`」当判据，那是调度器的输出。

## 上游数字
同一 GPU、DSL 4.6.1，同一段的八个变体（GPU 型号条目未写）：
- 宽字读标志：每循环体 `LDS` 17 → 2，全核 51 → 6，**耗时 −4.7%**（多出 16 `LOP3` + 12 `SHF` + 18 `IADD3`）。
- `fmax` 代替 `if`：`FSETP` 36/`FSEL` 36 → `FMNMX` 36，耗时 −1.2%。
- `arrive` 写在缩放前后：循环体都是 724 条指令，`BAR.ARV` 都在第 264 条，时间比 1.002，逐条同构。
- 交错 + 树：寄存器 227 → 245（无 spill），**耗时 +3.8%（变慢）**。

## 陷阱
- 宽字读要求每个 lane 的 16 个标志从 16 B 边界开始，否则读到邻居的位，编译不报错、数值错。
- 发布方的 `STS` 必须在 `arrive` 之前，对端的 `LDS` 必须在 `sync` 之后；反过来是竞态且不报错。
- 只让 leader 在运行时 `if` 下写 smem 是分歧区域；让同一 quad 的 4 个 lane 写同一个字、同一个值才是无分支写法。
- named barrier 的线程数写错不报错、不告警，只是永远不放行。

来源：ForgeKernel `hw_kb/cutedsl/sm90/softmax_segment_ilp.md`（Apache-2.0）。条目的认证状态：✅ GPU-certified——认证作业的十条合同全部 `PROBE PASS`，数值合同 max_diff=5.94e-06，CuTe DSL 4.6.1；探针未随发布。
