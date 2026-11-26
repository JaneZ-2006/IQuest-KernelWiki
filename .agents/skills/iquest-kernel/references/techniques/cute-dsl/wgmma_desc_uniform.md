<!-- tags: gemm, attention; symptoms: reg-pressure, spill; sm90: sm_90a; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core; h20: untested -->
# wgmma_desc_uniform：让 WGMMA 的 smem 操作数 descriptor 留在 uniform 寄存器（UR）里，不占每线程寄存器配额

**适用** 主循环里常驻 4–6 个 WGMMA descriptor（多条 GEMM 链的 A/B、多缓冲的 B），且 descriptor 的切片坐标是运行时值（stage 号、warpgroup 号、块号）。
**SM90** 需 sm_90a：`wgmma.mma_async` 的 `desc-a` / `desc-b` 是 64-bit `.u64` matrix descriptor，SASS 里写作 `desc[UR*]`，只能从 uniform 寄存器堆读。

## 症状
- 唯一的触发判据：**`R2UR` 条数 ÷ WGMMA（`*GMMA`）条数 ≥ 2**（探针实测 4：2 个操作数 × 每个 2 个 dword，每次发射前全部重搬）。比值 ≈ 0 说明病因不在这里，不要动。
- 伴随现象：`LDL` / `STL` 出现而寄存器数（被 launch bounds 钉住）不动。一个 descriptor 掉进普通寄存器要占 2 个 dword × 整个循环的寿命。
- 不要用 spill 的体量反推病因大小：fragment 是数组，要么整体在寄存器、要么整体进栈帧；十几个 dword 的税可以把一整组累加器挤出去。

## 做法
r1：对进入 `partition_A/B` 的每个运行时切片坐标，在**使用点**重新用 `make_warp_uniform` 标记（标记不随派生传递，不过 `scf.if` 和函数边界）。A/B 用 `get_slice(0)`，只有 C 用 `get_slice(tid)`。

```python
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    wg = cute.arch.make_warp_uniform(warp_idx // 4 - 1)
    par = cute.arch.make_warp_uniform(1 - wg)

    wgm = mma.get_slice(0)
    dA = wgm.make_fragment_A(wgm.partition_A(sA[(None, None, wg)]))
    dB = wgm.make_fragment_B(wgm.partition_B(sB[(None, None, par)]))
    acc = cute.make_rmem_tensor(wgm.partition_shape_C((M, N)), cutlass.Float32)
```

反例（只少两处重标）：

```python
    wg = warp_idx // 4 - 1        # <<< a derived value; ptxas cannot prove invariance
    par = 1 - wg
```

止血手段（不是修复）：把 consumer 的 `setmaxnreg.inc` 目标抬一档（8 的整数倍），仍须满足总量 ≤ 65536。
条目只给了 CuTe DSL 写法，没有给 `make_warp_uniform` 的 CUDA C++ 对应物；SASS 判据与语言无关。

## 判据
助记符必须按 opcode 位置提取（整行 grep 会把操作数名 `UR4` / `URZ` 也数进去）：

```bash
cuobjdump -sass a.cubin > s.txt
opc() { sed -nE 's#.*/\*[0-9a-f]{4,}\*/[[:space:]]+(@!?[A-Z0-9_]+[[:space:]]+)?([A-Z][A-Z0-9_.]*).*#\2#p' s.txt | cut -d. -f1; }
opc | grep -cE '^R2UR$'                 # numerator
opc | grep -cE 'GMMA$'                  # denominator
grep -cE '[A-Z]*GMMA.*desc\[UR' s.txt
opc | grep -E '^U' | grep -vcE '^ULDC$'
cuobjdump -res-usage a.cubin        # REG / STACK
opc | grep -cE '^(LDL|STL)$'        # must be 0
```

- 探针契约：对照侧 `R2UR ≥ 2 × GMMA 条数`，标记侧 `R2UR ≤ GMMA 条数 / 8`。
- 统计 uniform 运算时不计 `ULDC`（每个 kernel 都有），也不计 `R2UR` / `S2UR` / `VOTEU` / `REDUX`（它们是跨寄存器堆的搬运，失败侧反而最多，计入会让判据反号）。
- 量「这个写法值几个寄存器」时去掉 launch bounds（128 线程、单 warpgroup）：`REG(对照) − REG(标记)` 就是价格。

## 上游数字
- 探针（GPU 认证）：5 个 descriptor 定价 **+20** 个每线程寄存器；`R2UR` 1 对 288；两侧数值逐位相同。
- 反面读数（KEEP 评测）：没先读比值就落地标记，并把七个相位从调用点提到循环顶部，0.4922 → 0.5137 ms（**慢 4.37%**），`spill_ld` 0 → 393,216；两个动作混在一次改动里拆不开。硬件型号条目未写。

## 陷阱
- `make_warp_uniform` 是断言不是转换：标错不报错，**静默算错**。warpgroup 号 / stage 号 / 块号可以标，lane 号不行。
- 比值 ≈ 0 时不要标；也不要为了「变成一个 uniform SSA 值」把相位 / 下标提到循环顶部——那会拉长寿命，在配额边缘直接变成 `LDL/STL`。
- 用 `get_slice(tid)` 建 A/B descriptor 会亲手把 warpgroup 量变成每线程量；用 `get_slice(0)` 建累加器分区会让 128 个线程写同一地址。
- `get_slice(tid)` 派生的分区（`partition_C`、copy 的 `partition_S/D`）进不了 UR：每个缓冲只留一个常驻基址，在调用点才消费运行时坐标，不要把 N 个切好的视图提到循环外（这一条未经本条目探针单独裁决）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_desc_uniform.md`（Apache-2.0）。条目的认证状态：GPU 认证（两个探针，`PROBE PASS max_diff=0.0`，七项与十项契约全部通过）；UR 槽位数量来自外部逆向资料、未经验证；r2 一节未单独裁决；负面读数为 KEEP 认证。条目未写 DSL 版本。
