<!-- tags: attention, gemm; symptoms: smem-conflict; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# wgmma_cfrag_publish_stsm：WGMMA 的 fp32 累加器（64×N）经逐元素段后打包成 bf16，用 4 条 STSM 发布到 smem 交接面

**适用** 一条 WGMMA 的结果（如 softmax 概率或其梯度）经过缩放 / 减乘广播标量 / exp2 后，要作为下游 MMA 的 A 或 B 操作数；即「真的要经 smem 转置交接」的链式 attention。
**SM90** 需 sm_90a：上下游都是 WGMMA；`stmatrix` 与 `shfl.sync.idx` 本身不要求 sm_90a。

## 症状
- 机制 A 缺失：循环体里每元素一条标量 `STS`（条数 ≈ 元素数），SASS 里没有 `STSM`。
- 机制 B 缺失：逐元素段消费的广播标量（沿 N 广播的 lse / delta 之类）在循环体里逐元素 `LDS` 重读，条目称这种写法钉死在 smem-gather 下界，ptxas 合并不掉。
- 机制 C 缺失：面的连续方向与写入成员不一致，逆着 swizzle 纹理写。

## 做法
一个 `LayoutEnum` 驱动四处（store-op 成员 / C-atom / smem atom 族 / `order`）：

```python
E = LayoutEnum.ROW_MAJOR
contig = M if E.is_m_major_c() else N
face_atom = warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(E, bf, contig), bf)
face_layout = cute.tile_to_shape(
    face_atom, (M, N), order=(1, 0) if E.is_m_major_c() else (0, 1))
store_op = sm90_utils.get_smem_store_op(E, elem_ty_d=bf, elem_ty_acc=f32)
atom_c = cute.make_copy_atom(
    cute.nvgpu.warp.StMatrix8x8x16bOp(E.is_m_major_c(), 4), bf)
r2s = cute.make_tiled_copy_S(store_op, cute.make_tiled_copy_C_atom(atom_c, mma))
```

机制 B：每个 warp 只暂存一次标量（`NSTAT × JMAX` 条 64-bit LDS），之后用 shuffle 广播；标量 slab **不能** swizzle。

```python
sPair = cute.make_tensor(sStat.iterator,
                         cute.make_layout((NSTAT, 2, NPAIR), stride=(N, 1, 2)))
rStat = ALLOC((NSTAT, 2, JMAX), f32)          # [stat, parity (even/odd N), slot]
for ns in cutlass.range_constexpr(NSTAT):
    for j in cutlass.range_constexpr(JMAX):
        cute.autovec_copy(sPair[(ns, None, 32 * j + lane)], rStat[(ns, None, j)])

for v in cutlass.range_constexpr(cute.size(acc) // 4):
    q = cS[4 * v][1] // 2          # runtime pair index
    j = (4 * v) // 32              # compile-time constant: register slot
    src = q % 32                   # runtime: feeds the shfl source lane, legal
    s00 = cute.arch.shuffle_sync(rStat[(0, 0, j)], src)   # stat0 @ even n
    s01 = cute.arch.shuffle_sync(rStat[(0, 1, j)], src)   # stat0 @ odd n
    for sub in cutlass.range_constexpr(4):
        i = 4 * v + sub
        s0 = s00 if sub % 2 == 0 else s01   # trace-time ternary choice, no if statement
        x = acc[i] * f32(0.5) - s0
        acc[i] = cute.math.exp2(x, fastmath=True) * s1
```

机制 A：f32→bf16 打包后一次 `cute.copy`。

```python
thr = r2s.get_slice(tidx)
tRS_sD = thr.partition_D(face)
tRS_acc = r2s.retile(acc)
stg_layout = cute.make_layout(cute.shape(thr.partition_S(face))[:3])
stg32 = ALLOC(stg_layout.shape, f32)
stg16 = ALLOC(stg_layout.shape, bf)
for v in cutlass.range_constexpr(cute.size(stg32)):
    stg32[v] = tRS_acc[v]
stg16.store(stg32.load().to(bf))              # cvt packing
cute.copy(r2s, stg16, tRS_sD)                 # <- 4 STSM.16.M88.4
cute.arch.fence_view_async_shared()
cute.arch.sync_threads()        # for a cross-warpgroup handover, replace with a barrier_arrive / barrier pair
```

`ALLOC` 是按形状分配寄存器张量：`cute.make_rmem_tensor`（旧名 `cute.make_fragment`，部分版本已删）。

## 判据
`cuobjdump -sass`，按 opcode 族分类（裸 `STS` 没有 `.U32` 后缀，按字面正则会漏）：
- `STSM.16.M88.4` 条数 == 4 × 每 warpgroup 的 64×64 tile 数；
- 除 `STS.128` 外的 `STS` 族条数 == 0；
- `SHFL` 条数 ≥ `2 * NSTAT * (NELEM_T // 4)`（`NELEM_T` = 每线程元素数）。

数值正确不等于机制正确：转置与非转置成员给出逐格相同的数，只有指令足迹能区分。

## 上游数字
没有计时认证。探针只有四项契约：数值逐格正确（`max_diff=0.0`）、`STSM.16.M88.4 == 4`、非 `STS.128` 的 STS 族为 0、`SHFL` 下界。

## 陷阱
- 广播要「每个 stat × 每个奇偶」各一次 shuffle；只 shuffle 偶数位会把奇数 N 的元素算错。
- `j` 必须是编译期常量（否则寄存器数组落到 local memory），`src` 才是运行时值；改 tiler / atom 布局后要重新核对。
- `get_smem_store_op(E, …)` 与 `StMatrix8x8x16bOp(E.is_m_major_c(), 4)` 必须出自同一个枚举，只改一处会让 SASS 不变或 `cute.copy` 报值数不匹配。
- STSM（generic proxy）到 MMA descriptor（async proxy）之间 `fence_view_async_shared()` 和会合都不能少，缺一得到 0 或垃圾。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_cfrag_publish_stsm.md`（Apache-2.0）。条目的认证状态：已验证（`PROBE PASS max_diff=0.0`，四项契约通过），基于 nvidia-cutlass-dsl 4.4.2；探针未随条目发布。
