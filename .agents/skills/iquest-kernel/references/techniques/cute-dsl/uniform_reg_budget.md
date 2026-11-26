<!-- tags: any; symptoms: spill, reg-pressure; sm90: yes; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# uniform_reg_budget：把地址/簿记这类 warp 内不变的整数量留在 uniform 寄存器（`UR*`）里，不占每线程寄存器配额

**适用** 寄存器吃紧（spill，或寄存器数卡住驻留线程数）且工作集里有大量地址运算、循环簿记、stage 下标、描述符偏移的 kernel。浮点中间量不适用。
**SM90** 可用：条目称整数专用的 uniform 数据通路与每 warp 的 `UR*` 寄存器堆自 Turing（sm_75）起就有；条目的实验环境用了 `setmaxnreg`（那部分需 sm_90a），但 UR 机制本身不依赖它。SASS 语义无官方规范，条目只断言探针实测到的效果。

## 症状
- `LDL`/`STL` > 0，而扣掉累加器之后的工作集明显大于浮点临时量应有的数量。
- 簿记链的**种子**里混入了 `tidx` / `lane_idx()`（哪怕只有一次加法）：SASS 里该链全是普通 `IADD3`/`IMAD`/`LOP3`，没有 `U` 前缀的指令。

## 做法
同一条整数簿记链，落在哪本账取决于它是否 warp 不变：只由 `bidx` / `warp_idx` / 编译期常量推出 → `UR*`，不计入每线程配额；混入 lane 分量 → `R*`，每线程一份。**规则：把 `tidx / lane_idx()` 推到使用点，不要放进种子。**

```python
base = cute.arch.make_warp_uniform(bidx * STRIDE_C + 13)   # explicit mark
for i in cutlass.range_constexpr(P):
    base = (base ^ (i + 7)) * M + (i + 3)   # the whole chain stays in UR
val = mIn[base + tidx]        # address = uniform base + per-thread offset
```

反例：`base = bidx * STRIDE_C + 13 + tidx`——一个 `+ tidx` 把整条链翻进 `R*`。`make_warp_uniform` 只是给编译器的提示，不能把真随 lane 变的量变成 uniform；由 `bidx` 推出的量 ptxas 本来就能证明不变，标记的价值在于不依赖 ptxas 的证明能力（运行时 stage 下标、经 smem 往返的值会打断证明）。

CUDA C++ 对照（非条目原文；CUDA 12.8 `-arch=sm_90a` 编译核对：下面种子不含 `threadIdx.x` 的版本有 19 条 `U*` ALU 指令，种子加上 `+ threadIdx.x` 后为 0 条）：

```cpp
unsigned base = blockIdx.x * stride + 13;
for (int i = 0; i < 8; ++i) base = (base ^ (i + 7)) * 2654435761u + (i + 3);
out[blockIdx.x * blockDim.x + threadIdx.x] = in[(base & 1023) + threadIdx.x];
```

次一级动作：循环携带的标量就地更新，不留历史值（`m_old` 用完立刻死）；不要用**运行时下标**索引寄存器数组（整个数组会被放进局部内存）。条目注明这一段未被本条目的探针单独裁定。

## 判据
- spill 的绝对判据：`cuobjdump -sass <cubin> | grep -cE '\bLDL\b|\bSTL\b'` 必须为 0（看绝对值，不看两个变体的差）。
- 链真的进了 UR：`cuobjdump -sass <cubin> | grep -cE '\bU(IADD3|IMAD|LOP3|SHF|MOV|PRMT|LEA|SEL)\b'` 与链深同量级。**`ULDC` 不算**（它是读 kernel 参数的常量区，每个 kernel 都有）。
- 用了 `setmaxnreg` 时先确认它没被静默丢弃：PTX 里 `.reqntid <N>` + `.minnctapersm 1` + `setmaxnreg.dec…` + `setmaxnreg.inc…` 四者齐全；缺 `.minnctapersm` 时 ptxas 会静默丢掉 `setmaxnreg`。

## 上游数字
没有计时认证。探针（384 线程 CTA，producer `.dec 72` + 两个 consumer `.inc 216`；每线程基链深 `B = 184`，簿记链深 `P = 40`）：uniform 版 `u_alu = 83`、`S2UR = 1`、`LDL/STL == 0`；种子加 `+ tidx` 的对照 `u_alu = 0`、`S2UR = 0`、`LDL/STL > 0`（需求 `B + P = 224` 越过 216）；两者数值都与 int32 参考逐位相同。条目另引：某参考实现上非累加器工作集 `W = 97`，大于任何单个累加器。

## 陷阱
- 链上**任何一级**混入 lane 分量，从那一级起全部翻回普通寄存器；审代码要看种子和每一级的输入，不是最后一行。
- UR 是整数通路，浮点临时量进不去；UR 数量有限（外部逆向资料称每 warp `UR0..UR62` + `URZ`，条目未验证），溢出部分静默回到普通寄存器。
- warp 不变量写进 smem 再读回，读回的值就不再被视为 uniform；也不要把它放进每线程的 fragment。
- 不要用每线程寄存器数（`REG:` / `launch__registers_per_thread`）报告进展：在 `.reqntid` + `min_blocks_per_mp=1` 下它由 launch 边界定死，不随工作集变。

来源：ForgeKernel `hw_kb/cutedsl/sm90/uniform_reg_budget.md`（Apache-2.0）。条目的认证状态：✅ GPU-certified——`PROBE PASS max_diff=0.0`，六条合同全过（含 uniform 版无 spill 与对照有 spill 同轮成立）；「就地更新」一节未被探针单独裁定；UR 槽位数与硬件背景为外部逆向资料；DSL 源码按 4.6.1 阅读，条目称 4.4.2 同名同位置。探针未随发布。
