<!-- tags: any; symptoms: smem-conflict, load-sink, slow-math; sm90: yes; evidence: neutral; bound: memory, compute; role: diagnostic; needs: none; h20: untested -->
# tri_forward_subst_shfl：小三角块的串行前代——每 lane 用 `LDS.128` 常驻自己那一行，`SHFL.IDX` 广播打包字，依赖链上只剩 FFMA/FSEL

**适用** 16-bit smem 面上 8×8 / 16×16 **单位下三角块**的就地求解/求逆 `(I + A) X = I`，以及任何「逐行依赖的小递推，操作数在共享内存里」的段：矩阵指令接不了，唯一的杠杆是把每步的操作数从 smem 搬到寄存器 + 跨 lane 广播。
**SM90** 可用：`shfl.sync.idx`、128-bit `ld`/`st`、`setp`/`selp` 都是通用 PTX；条目在 sm90 树上 GPU 认证。

## 症状
- 递推里嵌着逐元素 smem 读：`s = s + Float32(face[(r0 + i, r0 + j)]) * x[j]`，写回是逐元素 `face[(r0 + i, r0 + c)] = BFloat16(x[i])`。
- 该段 SASS：`LDS.U16` 条数 ≈ NB(NB−1)/2（NB=16 时 120），`STS.U16` ≈ NB，`SHFL.IDX` 没有或个位数；外加同样多的 bf16→f32 转换。
- 只见 `STL` 不见 `LDL`：不是寄存器压力，而是只写的局部栈帧（标量表用了运行时下标）。

## 做法
1. **常驻行**：lane 只读自己那一行（8 个 bf16 = 16 B = 一条 `LDS.128`；16 个 = 两条），以 **32-bit 打包对**留在寄存器里，不解包。
2. **跨 lane 广播**：第 i 步需要的 `A[i][0..i-1]` 在 lane i 手里，用 `shfl.sync.idx` 把打包字发给全 warp。这些字只依赖 load、不依赖 x，所以 SHFL 全在依赖链之外。
3. **链上只有 FFMA + 一条 FSEL**：解包是位运算（bf16 就是 f32 的高半字：`lo = w << 16`，`hi = w & 0xffff0000`），单位对角线用谓词选择，结果列在 f32 里累加，最后**一次**打包成 bf16，用 `STS.128` 写回自己那一行。

```python
for i in cutlass.range_constexpr(NB):
    s = cutlass.Float32(0.0)
    for q in cutlass.range_constexpr((i + 1) // 2):  # the words holding the first i elements of row i
        w = cute.arch.shuffle_sync(rW[(q % 4, q // 4)], base + i)   # source lane differs per lane, legal
        s = s + _bf16_lo(w) * x[2 * q]               # lo = w << 16  (bit op, not F2F)
        if cutlass.const_expr(2 * q + 1 < i):
            s = s + _bf16_hi(w) * x[2 * q + 1]       # hi = w & 0xffff0000
    x[i] = _sel_eq(i, c, cutlass.Float32(1.0), -s)  # setp.eq + selp: unit diagonal, branch-free
```

条目的 PTX 体：`shl.b32 t, $1, 16;` / `and.b32 t, $1, 0xffff0000;` 后 `mov.b32 $0, t;`；选择是 `setp.eq.s32 p, $1, $2; selp.f32 $0, $3, $4, p;`。

三种持有方式（NB=8 / 16 的 `SHFL.IDX` 总数）：
- **按列持有**（默认）：16 / 64，SHFL 不在链上，块以 **X^T** 落地（下游若用矩阵指令读，换 `LdMatrix8x8x16bOp` 的转置成员即可）。
- 按行持有：21 / 105，SHFL 在链上（第 j 步等 lane j 算完），以 X 落地。
- **转置方程回代**（`X(I+A)=I`，i 递减）：NB=16 时 64 条 SHFL、120 条 FFMA、16 条 FSEL、2 `LDS.128` 进 2 `STS.128` 出，SHFL 不在链上，以 X 落地（只认证了 NB=16）。

## 判据
把求解段用编译期开关编进/编出，各自 `cuobjdump -sass` 计数取**差**：`ΔLDS.128 ≥ NW`，`ΔSTS.128 ≥ NW`（NW = NB/8），窄的/标量 `LDS`、`STS` 增量为 0，`ΔSHFL.IDX = Σ_{i<NB} ceil(i/2)`（按列 16 / 64）或 `Σ_{j<NB-1} j`（按行 21 / 105）或 64（回代，NB=16），`STL = LDL = 0`。

## 上游数字
两种写法的周期差**没有计时合同**，条目明言只认证数值与差分计数。一次落地读数：level 0 从「2 warp × 每 warp 2 块、按行持有」改成「4 warp × 每 warp 1 块、转置方程回代」，整核 gate window 0.5482 → 0.5632 ms（**+2.74%，变慢**），两个变量混在一次改动里，无法拆分。硬件型号条目未写。

## 陷阱
- 缩短这条链不等于整核变快：先用消融（把该段 stub 掉）确认它在关键路径上，再花这次改写。
- 用 `Float32(BFloat16)` 解包会走转换管线（`F2F`/`PRMT`）；用两条整数指令。
- 整段必须在 warp 一致的守卫里（`if wid < K`）；`shfl.sync` 外面套 lane 分歧的谓词会挂死或读到未定义值。广播源 lane 可以是运行时值且各 lane 不同。
- 标量表只有在**编译期下标**下才是寄存器，运行时下标会开局部栈帧（`STL`/`LDL`）；按行持有时广播的 X 行保持 f32，不要先打包成 bf16（把舍入带进递推）。NB=32 应分块，不要硬推。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tri_forward_subst_shfl.md`（Apache-2.0）。条目的认证状态：✅ Verified——按列/按行三条数值合同 + 差分 SASS 计数 + `STL = LDL = 0` 全过（`PROBE PASS max_diff=0.00012207`）；转置方程回代变体另一探针 ✅ Verified（`ΔSHFL.IDX = 64`，`ΔLDS.128 = ΔSTS.128 = 2`）；探针未随发布；未注明 DSL 版本。
