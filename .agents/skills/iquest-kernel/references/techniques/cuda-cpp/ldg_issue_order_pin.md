<!-- tags: elementwise, reduction, stencil, attention, any; symptoms: load-sink; sm90: yes; evidence: static; bound: memory; role: technique; needs: none; h20: limited -->
# ldg_issue_order_pin：把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环）

**适用** 线程开头发出几组互相独立的全局读、然后才开始浮点运算的 kernel。ptxas 为了省寄存器，可能把后用的那几组 `LDG` 下沉到前一组的第一个 FP 消费者之后（甚至越过 `BAR`），多出一次串行的内存往返。
**SM90** 可用：只用到 `ld.global.nc.v4.b32`（128 位）、整数 `xor/and/or`、`setp` / `bra`；两种写法的小规模版本在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编（只编译）。条目的下沉计数是在 sm_100 上读的，ptxas 在 sm_90 上是否下沉要自己数 SASS。

## 症状
按 SASS 判断，不按源码：线性 SASS（`cuobjdump -sass`）里某条 `LDG` 的序号大于「第一条 `LDG` 之后的第一条 `FADD/FMUL/FFMA/MUFU/HFMA2`」（排在所有 `LDG` 之前的 FP 指令是地址 / 初始化运算，不算）。源码里读已经全写在最上面，SASS 里却有一部分落在 FP 链中间或 `BAR` 附近。

## 做法
| 方法 | 怎么约束 ptxas | 代价（探针读数） |
|---|---|---|
| A 依赖令牌 | 后用各组的全部结果字 xor → 与一个运行时为 0 的 kernel 参数 AND → OR 进**每个**先用的字 | 先用组要等全部读落地；REG 48 → 56 |
| C 单趟循环 | 全部读写进**一个**内联 PTX 块，外面包一个只跑一次的回跳循环 | ptxas 复制循环，静态 `LDG` 数变 3 倍（运行时只跑一份）；REG 48 → 56 |

```cpp
__device__ __forceinline__ void ld4(const char* p, uint32_t* w) {      // not volatile: lets ptxas schedule freely
  asm("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(p));
}

// ---- A dependency token: Z is a kernel parameter that is 0 at runtime (the host passes 0); the compiler cannot prove it is 0
uint32_t w[12 * 4];
for (int g = 0; g < 12; ++g) ld4(base + g * GSTR, &w[4 * g]);
uint32_t t = 0;
for (int i = 16; i < 48; ++i) t ^= w[i];       // all result words of the later-used groups (4..11)
t &= (uint32_t)Z;                              // always 0, but ptxas can only wait for all of them to land
for (int i = 0; i < 16; ++i) w[i] |= t;        // OR into every early-consumed word (integer domain: bit pattern unchanged)
/* ... FP work of the early-consumed groups, block reduction (__syncthreads), then use the later-used groups ... */

// ---- C single-trip loop: all loads in one asm block; c starts at Z, after subtracting 1 setp.ge is false, the body runs only once
asm volatile("{\n\t.reg .pred q;\n\t.reg .b32 c;\n\tmov.b32 c, %49;\n"
             "PIN_LOOP:\n\t"
             "ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%48+0];\n\t"
             "ld.global.nc.v4.b32 {%4, %5, %6, %7}, [%48+16777216];\n\t"
             /* ... the other groups: outputs %8 .. %47, address = %48 + immediate offset ... */
             "sub.s32 c, c, 1;\n\tsetp.ge.s32 q, c, 0;\n\t@q bra PIN_LOOP;\n\t}"
             : /* 48 x "=r"(w[i]) */ : "l"(base), "r"(Z) : "memory");
```

## 判据
`cuobjdump -sass`：第一条 FP 指令之后的 `LDG` 数为 0。C 写法按「`LDG` 条数是原来的整数倍、每条都带 `.CONSTANT`」验收。`cuobjdump -res-usage` 确认 `LDL/STL` 仍为 0，并核对 REG 增量。

## 上游数字
没有计时认证：只认证数值和静态 SASS 顺序，「不认证收益，要不要钉必须在自己的 kernel 上同一次作业里计时」。sm_100 探针读数（每线程 12 组 `ld.global.nc.v4.b32`，前 4 组在 block 归约之前消费；`__launch_bounds__(256, 1)` 和 `(256, 4)` 读数相同）：不钉时 **4/12** 条 `LDG` 沉到第一个 FP 之下（REG 48）；令牌版 0/12（REG 56）；单趟循环版 0/36（REG 56）；三者 `LDL/STL` 都是 0。

## 陷阱
1. Z 必须是运行时 kernel 参数。写成常量 0、`x * 0` 或任何编译器能证明为 0 的表达式，令牌被折叠、单趟循环被拉直，SASS 变回原样。
2. 令牌要 OR 进**每个**先用的字，并保持在整数域（位模式 OR）：浮点的 `x + 0*t` 在 inf / NaN 上会污染结果，也可能被折叠。令牌是「落地闸门」，想要「先到先算」就用 C。
3. C 里所有读必须在同一个 asm 块，标签写在 `{ }` 里；同一 kernel 里多次内联同一个带标签的 asm 块是否重名，条目没有测。
4. SASS 里没有 `LDG` 下沉时不要钉——那是纯代价（寄存器成本是真的：钉住后后用组的结果字从入口一直活到消费者）。读之后的运算每改一次都要重数。

来源：ForgeKernel `hw_kb/cuda/sm100/ldg_issue_order_pin.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（`ldg-pin-toyA-numeric` max_diff=0、`ldg-pin-toyA-sass`，探针未随发布附带）；只认证数值和静态 SASS 顺序，不认证收益。

## H20 实测

评测机探针：内存受限的拷贝里，每线程在途 load 从 1 条加到 2 条快 7%，2 条以上不再变快（3.55 TB/s 封顶）。所以这页的做法只在「每线程只有 1 条 load 在途」或小用例（延迟受限）时有收益，带宽受限的大用例不要指望它。 数据见 [H20 评测机实测](../../h20-probe.md)。
