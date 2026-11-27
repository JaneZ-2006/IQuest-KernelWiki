<!-- tags: any; symptoms: load-sink; sm90: yes; evidence: static; bound: memory; role: technique; needs: none; h20: untested -->
# guard_predicate_issue_distance：主循环内前向守卫分支的谓词若依赖本次迭代才取的长延迟值，把这次取数挪到上一迭代

**适用** 主循环体里有 `if flag[i] != 0: 可选段` 这类前向守卫分支（SASS 里 `@!P1 BRA <skip>`），且每 SMSP 上只有 1–4 个 warp（大预算 warp 专门化 kernel 的常态）。warp 很多时别的 warp 会盖住这段延迟，本条不适用。
**SM90** 可用：条目就是针对 SM90 前向守卫分支写的，不依赖特殊指令。

## 症状
- SASS：循环体（回边区间）内有带谓词、目标在自身之后的 `BRA`；从该 `BRA` 反向追谓词寄存器的依赖闭包，最近的长延迟指令（`LDG`/`LD`/`LDL`/`LDS`/`LDSM`/`LDGSTS`/`MUFU`/`ATOM*`/`I2F`/`F2I`）距它 **≤ 8 条指令**（`d_src ≤ 8`）。
- 寄存器、spill、smem 字节、DRAM 比例都正常，但每次迭代在这一两条分支前站几百周期。
- 条目的主判据是 NCU 逐 PC 账本（一两条 `BRA` 占 ≥5%，主导 stall 是 `long_scoreboard`/`short_scoreboard`），我们拿不到，只能用上面的静态距离。
- 不属于本条：回边分支（循环控制）；附近有 `BSSY`/`BSYNC` 的发散分支；等 barrier 的分支。

## 做法
warp 在守卫谓词就绪前无法越过 `BRA` 发射。编译器不会跨回边提前取数（那是软件流水），也不会把分支后的工作提到分支前（那是推测），所以只能改源码。三种写法控制流完全相同，只差**何时取输入**：

```python
# (b1) 待修形式：本迭代取、当场比较、当场分支
for i in cutlass.range(n_iter, unroll=1):
    f = mFlag[(bidx, idx_of(i))]      # long latency: only issued this iteration
    if f != 0:                        # predicate computed right at the branch
        ...                           # optional section
    ...

# (b2) 输入做成循环携带（lookahead）——先做这个
f = mFlag[(bidx, idx_of(0))]              # prologue: fetch one slot first
for i in cutlass.range(n_iter, unroll=1):
    f_next = mFlag[(bidx, idx_of(i + 1))]  # this iteration issues the next iteration's fetch
    if f != 0:                             # consumes the value fetched in the previous iteration
        ...
    ...
    f = f_next                             # loop-carried

# (b3) 连比较也提前一迭代，分支消费循环携带的 Boolean
p = mFlag[(bidx, idx_of(0))] != 0
for i in cutlass.range(n_iter, unroll=1):
    p_next = mFlag[(bidx, idx_of(i + 1))] != 0
    if p:
        ...
    ...
    p = p_next
```

(b4) 可选段只有几条指令时写成三元表达式 / `cutlass.select_` 的谓词化算术，`BRA` 消失；代价是两条路径的工作都发射。CUDA C++ 里是同样的循环携带变量结构（条目未给 C++ 原文）。
多取的一格：最后一次迭代会读 `idx_of(n_iter)`，要么数组多留一格，要么钳位下标 `min(i + 1, n_iter - 1)`（钳位那格的值不会被消费）。

## 判据
1. 改前改后循环体内守卫 `BRA` 条数相同，`FADD+FFMA / BRA` 与 `LDG / BRA` 两个比值相差 ≤ 2%（否则改的不只是距离）。
2. `d_src` 从 ≤8 变成 ≥ 一个循环体长度（闭包跨回边）。量的时候把循环体复制一份再反向走（`body + body`），否则上一迭代产生的谓词会读成「无生产者」。
3. `d_prod`（最近的谓词生产者 `ISETP` 到 `BRA`）小而 `d_src` 大是健康的，不要只报 `d_prod`。
4. 同一作业内 kernel 时间下降；收益通常是个位数百分比，不要用抖动超过它的测量验收。

## 上游数字
条目没有给出具体加速数字，只说收益「通常是个位数百分比」；GPU 探针六项契约（三种写法数值相同、纯距离轴、`d_src` 有区分力、已定价）通过，具体读数在其 `index.md` 状态栏，条目正文未列。

## 陷阱
1. 只把 `ISETP` 挪远而取数仍在本迭代 = 零收益；延迟在取数上，不在比较上。改后必须机读 `d_src`。
2. 先固定展开（`cutlass.range(..., unroll=1)`，C++ 里对应不让循环被展开）再取读数；两个变体展开因子不同则不可比。
3. 别丢掉循环外「先取一格」的 prologue：缺了它第一迭代消费未初始化值，数值上常常看不出来，只在边界形状偶尔出错。
4. DSL 里 `a or b` 两个运行期操作数都会求值，没有短路；被守卫段太短时 ptxas 已自行 if-convert 成 `@P0 FADD ...`，没有 `BRA`，本条不适用，也不要为了套用它把段写长。

来源：ForgeKernel `hw_kb/cutedsl/sm90/guard_predicate_issue_distance.md`（Apache-2.0）。条目的认证状态：由该仓库的 GPU 探针认证（六项契约 C1–C6，探针未随发布），结论记在其 `index.md` 的状态栏；条目未注明 DSL 版本。
