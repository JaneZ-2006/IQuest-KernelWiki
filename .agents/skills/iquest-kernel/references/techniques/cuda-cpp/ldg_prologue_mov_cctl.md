<!-- tags: gemm, attention, gather-select, any; symptoms: load-sink; sm90: idea-only; evidence: static; bound: memory; role: technique; needs: none; h20: untested -->
# ldg_prologue_mov_cctl：越界行用地址钳位代替「谓词读 + 清零」，去掉读之前的一串清零指令

**适用** 寄存器直喂（global → 寄存器 → `mma.sync`，或任何读完直接算）的 kernel 序幕里，用「先 `mov.b32 r, 0` 再 `@p ld`」处理越界行；并且越界行只影响它自己那部分输出、那部分输出本来就被 store 侧的边界判断丢弃。
**SM90** 思路可用、指令不同：条目用 `ld.global.nc.v8.b32`（256 位，sm_100 才有）；sm_90 上换成 `.v4.b32`。下面的 128 位改写在本仓库 CUDA 12.8 `-arch=sm_90a` 下只做了编译验证，条目的计数来自 sm_100，要在 sm_90 上重读。

## 症状
第一条 `HMMA`（或第一条 FP 消费者）之前有一长串 `MOV R, RZ` / `CS2R R, SRZ`，条数 = 谓词读数 × 每条读的结果寄存器数（条目的 256 位读是 ×8）。它们与那条读写同一批寄存器（WAW），只能排在 `LDG` 之前，全挤在序幕里占发射槽。

## 做法
越界 lane 改读一条合法行（钳到 M−1），读不带谓词，清零整个消失；store 侧保留 `if (m < M)`。

条目原文（256 位，仅 sm_100）：
```cpp
// address clamping (zero writes: 0): out-of-bounds lanes read row M-1, the store side keeps the if (m < M) guard
int rc = row - (row >= M) * (row - (M - 1));             // pure arithmetic, no branch
asm("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
    : "l"(buf + (size_t)rc * ROW_BYTES));
```
sm_90 的 128 位改写（`.v8.b32` → `.v4.b32`；编译验证：钳位版出不带谓词的 `LDG.E.128.CONSTANT`、无清零；谓词+清零版出 2 条 `CS2R R, SRZ` + `@!P0 LDG.E.128.CONSTANT`）：
```cpp
// anti-pattern: predicate + zero fill
asm("{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, %5;\n\t"
    "mov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\tmov.b32 %2, 0;\n\tmov.b32 %3, 0;\n\t"
    "@p ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%6];\n\t}"
    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
    : "r"(row), "r"(M), "l"(p));

// address clamping
int rc = row - (row >= M) * (row - (M - 1));             // pure arithmetic, no branch
asm("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
    : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
    : "l"(buf + (size_t)rc * ROW_BYTES));
```
普通 C++ 写法同理：`x = (row < M) ? p[row] : 0` 改成读 `p[rc]`，输出侧丢弃。

## 判据
`cuobjdump -sass`（数值看不出来）：把第一条 `HMMA` 之前的全部指令当作序幕段，数 `MOV R, RZ` / `MOV R, 0x0` / `IMAD.MOV.U32 R, RZ, RZ, RZ`（各算 1）和 `CS2R R, SRZ`（各算 2），钳位后应为 0。累加器的初值要来自运行时值（如 `float bias` 参数），否则它的清零也混进这个计数。

## 上游数字
没有计时认证：探针里两种写法单波都是 9.38 µs，由 launch 开销主导，说明不了什么。sm_100 探针（每 lane 12 条 `ld.global.nc.v8.b32` 喂 24 条 `mma.sync.m16n8k16`，`__launch_bounds__(256, 1)`）：清零版序幕段 **96** 次清零（= 12 × 8），第一条 HMMA 是第 104 条 SASS 指令；钳位版 **0** 次，第一条 HMMA 是第 99 条；两者 `LDL/STL` 都是 0，REG 114 / 110，数值逐位一致。

## 陷阱
1. 钳位只在越界结果被丢弃时正确：越界 lane 读到真实数据，乘积是非零垃圾；一旦去掉 store 侧的 `m < M`，就写出错值。
2. 越界元素必须作为**真零**参与计算时（例如沿 K 归约方向越界），不能用钳位。
3. 清零不能挪到读之后：`mov 0` 和 `@p ld` 写同一批寄存器（WAW）。
4. 条目标题里的 prefetch（`prefetch.global.L2` → `CCTL`）摆放那一半在 CUDA 侧未认证，条目没有覆盖。

来源：ForgeKernel `hw_kb/cuda/sm100/ldg_prologue_mov_cctl.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（`ldg-prologue-zero-fill`、`ldg-pin-toyB-numeric` max_diff=0，探针未随发布附带）；只认证 SASS 形态和数值，不认证收益。
