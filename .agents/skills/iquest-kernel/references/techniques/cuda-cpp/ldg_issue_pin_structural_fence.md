<!-- tags: gemm, attention, any; symptoms: load-sink, reg-pressure, spill; sm90: idea-only; evidence: mixed; bound: memory, compute; role: technique; needs: none; h20: untested -->
# ldg_issue_pin_structural_fence：全局读直接喂 `mma.sync` 时用结构性栅栏钉住 `LDG`；稳态批次先量提前量，别硬钉

**适用** 绕过 smem 的「global → 寄存器 → `mma.sync`」供数：一批全局读的结果直接当 MMA 操作数寄存器，源码里整批先发再消费，但 ptxas 把一部分 `LDG` 下沉到第一条 `HMMA` 之后。
**SM90** 思路可用、指令不同：条目用的是 `ld.global{.nc}.v8.b32`（`LDG.*.256`，256 位全局读只有 sm_100 才有；在本仓库 CUDA 12.8 `-arch=sm_90a` 下报 `Illegal vector size: 8`）。sm_90 上换成 `.v4.b32`（`LDG.E.128`）。条目的全部 SASS 计数和计时来自 sm_100 的 256 位形状，在 sm_90 上都要重读。

## 症状
SASS（按路径切开后）里有 `LDG` 位于该路径第一条 `HMMA` 之后，而源码里它写在消费之前。**不要用 REG 离上限多远来判断会不会下沉，先数 SASS**。

## 做法
ptxas 不会越过的两种**结构**（`asm volatile` 和 `"memory"` clobber 都不是栅栏，只约束前端）：
- **A：组后放 `membar.cta`**，读用弱 `ld.global`（不带 `.nc`）——真正的内存栅栏。
- **B：整组写进一个 asm，包在 asm 内部一个运行时谓词分支里**——基本块边界，读可以保留 `.nc`。

sm_90 的 128 位改写（把条目的 `.v8.b32` 换成 `.v4.b32`，在 CUDA 12.8 `-arch=sm_90a` 下只做了编译验证：SASS 出 `LDG.E.128` ×2 → `MEMBAR.SC.CTA`，以及 `@P0 LDG.E.128.CONSTANT` ×2；没有在 GPU 上跑过）：
```cpp
// A: weak load + membar.cta after the group
__device__ __forceinline__ void ld4weak(const char* p, uint32_t* w) {
  asm("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
}
for (int k = 0; k < NCH; ++k) ld4weak(base + k * CHUNK_B, &w[4 * k]);
asm volatile("membar.cta;" ::: "memory");
// ... mma.sync over NCH chunks ...

// B: the whole group in one asm; guard is a kernel parameter that is true at runtime
asm("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %9, 0;\n\t@!q bra SKIP_GRP;\n\t"
    "ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%8+0];\n\t"
    "ld.global.nc.v4.b32 {%4, %5, %6, %7}, [%8+1024];\n\t"
    "SKIP_GRP:\n\t}"
    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
    : "l"(base), "r"(guard));
```
**k 循环稳态（给下一个 k-block 的那批读）**：SASS 里它们常一条条散在当前 k-block 的 HMMA 之间（「细流」）。先量提前量再决定动不动：取每条 `LDG` 的目的寄存器 → 向后找第一条**源操作数**含它的指令（HMMA，或拼 A 四元组的 `MOV` / `IMAD.MOV`）→ 中间隔的 HMMA 条数就是提前量。只数第一条 HMMA 之后发出的 `LDG`，看最小值和均值。最小稳态提前量 ≥ 一个 k-block 的 HMMA 数时，发射位置已不是瓶颈。

## 判据
`cuobjdump -sass`：第一条 `HMMA` 之后的 `LDG` 数为 0（多路径 kernel 在无谓词的 `EXIT` 处切开、逐路径数）。`cuobjdump -res-usage`：`LDL/STL` 必须仍为 0——`LDL/STL` 非零的「钉住」不算赢。钉之前先算账：每线程上限 ≈ 65536 / (线程数 × minBlocks)，向下取整到 8 的倍数，≤ 255。

## 上游数字
只认证 SASS 形态和数值，**不认证收益**；全部来自 sm_100、256 位读。
- 首批（每 lane 16 组 `.v8.b32` = 128 个结果寄存器，喂 32 条 `mma.sync.m16n8k16`，`__launch_bounds__(256, 2)` 即上限 128）：裸写法 **2/16** 下沉、REG 126、LDL/STL 0/0、15.01 µs；A 0/16、REG 128、LDL/STL **16 / 11**、16.29 µs；B 0/16、REG 128、**19 / 13**、16.38 µs。钉住更慢是这个玩具的构造决定的（活跃集必然超上限）；结果装得下时钉住的收益，条目没有 CUDA 侧读数。
- 稳态（较小 / 较大两档）：普通写法 LDL/STL 0/0、最小提前量 **1.4** / **1.05** 个 k-block、6.16 / 8.21 µs；A 整批 1/1、0.75、6.16 µs / **29/17**、0、**10.26 µs**；B 整批 **51/27**、0、**10.25 µs** / **101/45**、0、**14.36 µs**（慢 66% / 75%）。
- 真实 kernel 整体读数：k 循环按 kb 奇偶用两套固定寄存器名、下一批写在当前 k-block 第一条 HMMA 之后（不加栅栏），同作业几何平均快 0.32% / 0.42%。

## 陷阱
1. 钉住的是**源码里写在栅栏 / 块之前的每一条读**；活跃集 = 这些读的结果 + 累加器，超过每线程上限就 spill。
2. guard 必须是运行时值（由 kernel 参数算出），常量会被折叠、块边界随之消失；带标签的 asm 块每个 kernel 只内联一次。
3. `membar.cta` 有语义代价（对同线程之前的 store / red 也生效），而且只钉「不晚于」：ptxas 仍会把读往上提、插进前面的 HMMA 之间。弱读还要求该数据在 kernel 期间只读。
4. 稳态的「细流」不等于「晚」：命名、`volatile`、HMMA 的源码顺序都不是钉子；B 写法只用于「第一条 HMMA 之前」那一批，循环中间整批钉会大量 spill。

来源：ForgeKernel `hw_kb/cuda/sm100/ldg_issue_pin_structural_fence.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（`ldg-pin-b16-numeric` max_diff=0、`ldg-pin-b16-sass`；稳态部分为第二个探针 `PROBE PASS max_diff=0.0`；探针未随发布附带）；只认证 SASS 形态、提前量和数值，不认证收益；陷阱中关于「寄存器已到上限且提前量不足」的部分是推断。
