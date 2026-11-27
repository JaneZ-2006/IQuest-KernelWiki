<!-- tags: attention, gemm; symptoms: spill, reg-pressure, smem-conflict; sm90: sm_90a; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core; h20: untested -->
# cfrag_fused_pack_liveness：C-fragment 逐元素段的寄存器记账，以及 N 轴广播标量改成每 warp 取一次 + `shfl` 广播

**适用** WGMMA 累加器（64×N warpgroup，N=128 时每线程 64 个 fp32）上的逐元素段出现 spill，或段内每元素 / 每对从 smem 取行标量（转置累加器，广播轴在 N 轴）。
**SM90** 需 sm_90a：依赖 WGMMA C-fragment 的线性顺序和 `setmaxnreg`；「标量向量整 warp 驻留寄存器 + `shfl.sync.idx` 广播」的思路与 WGMMA 无关。

## 症状
- `cuobjdump -res-usage` 的 `STACK:`/`LOCAL:` 非零或 SASS 有 `LDL`/`STL`，而 `setmaxnreg` + `.minnctapersm` 已确认生效 ⇒ 是工作集问题，不是预算分配问题。
- 段内 `LDS` 数 = `NSTAT × NELEM/4`（每 4 个元素一次 64 位取数）：这已是 smem gather 的下界，改「每元素 / 每对」写法编译成同一指令流，零收益。

## 做法
**机制 3（记账，先做）**：按程序点而不是按 fragment 清单算峰值：
```
peak = A_flight（故意留在飞行中的 MMA 链的整块累加器）+ A_resident + A_residue（上游累加器的残留，通常个位数）+ W ≤ budget
```
`W = peak − Σ(该点存活的累加器)` 要实测，它常是最大项。超预算先量 `W`，不要先改打包写法，也不要为了「fragment 少」把两条 MMA 链串行化。

**机制 1（原位打包，只是写法，不省寄存器）**：按 k 升序写回同一 fragment 的第 k 个 32 位槽：
```python
p_i32 = cute.recast_tensor(acc, cutlass.Int32)
for k in cutlass.range_constexpr(cute.size(acc) // 2):
    p_i32[k] = cvt_f16x2_f32(f(acc[2 * k]), f(acc[2 * k + 1]))   # in place
```

**机制 2b（把读侧降到信息论下界）**：整个标量向量每 warp 驻留一次，pair 下标 `p` 放 lane `p % 32`、寄存器槽 `p // 32`；每个 4 元素组用两次 `shfl.sync.idx` 取。寄存器槽 `j = (4v)//32` 是编译期常量，运行时分量全放进 shfl 的源 lane 操作数：
```python
NPAIR = N // 2; JMAX = NPAIR // 32; lane = tidx % 32
sPair = cute.make_tensor(sStat.iterator,
                         cute.make_layout((2, NPAIR), stride=(1, 2)))
rStat = cute.make_fragment((2, JMAX), cutlass.Float32)      # 2*JMAX resident
for j in cutlass.range_constexpr(JMAX):
    cute.autovec_copy(sPair[None, 32 * j + lane], rStat[None, j])
for v in cutlass.range_constexpr(cute.size(acc) // 4):
    q   = tCcC[4 * v][1] // 2        # runtime pair index (tCcC = partition_C(identity))
    j   = (4 * v) // 32              # compile-time constant: independent of the lane
    src = q % 32                     # runtime, differs per lane -- legal
    s0 = cute.arch.shuffle_sync(rStat[(0, j)], src)   # even N
    s1 = cute.arch.shuffle_sync(rStat[(1, j)], src)   # odd N
    for sub in cutlass.range_constexpr(4):
        i = 4 * v + sub
        acc[i] = g(acc[i], s0 if sub % 2 == 0 else s1)
```
对应 PTX：`shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;`（CUDA C++ 里对应内建函数 `__shfl_sync(0xffffffff, val, src)`；条目未给出该拼写，未编译验证）。

## 判据
- spill 绝对值为 0（`STACK:`/`LOCAL:`、`LDL == STL == 0`）；判据是「放不放得下」，不是比较两个变体。`REG:` 在这里没用（384 线程 + `min_blocks_per_mp=1` 时被 launch bounds 固定在 168）。
- 机制 2b 生效：`SHFL ≥ 2 × 组数`，`1 ≤ LDS ≤ NSTAT × JMAX × 2`。读侧量的正式判据是 NCU 的 `wpwi`（我们拿不到）。

## 上游数字
- 原位打包 + 成对取 vs 整块 + 另开 fragment + 逐元素取：`(spill, REG, LDS)` 都是 `(0, 168, 32)`，完全相同。
- 机制 2b（N=128、两个行标量）：LDS 32 → 4，smem 读 wavefront ≥32 → 8，SHFL.IDX 0 → 64，驻留标量寄存器 2 → 8；`PROBE PASS max_diff=0.0`，没有端到端计时。
- 打包结果喂过 wgmma 后再开第二个类型视图做原位 RMW：spill 0/0 → 1,699,968/1,699,968，tensor 活跃 56.15% → 44.37%，gate 2.18 → 2.9641 ms（+36%）。
- 32 个因子跨整条链驻留（省 32 个 `MUFU.EX2`）：gate 0.4141 → 0.488 ms（+17.9%）；临时量借用已死 fragment 的寄存器（`cute.make_tensor(dead_frag.iterator, layout)`）：spill 7,022,592 → 0。

## 陷阱
- 不要用运行时值索引寄存器数组（`cute.make_fragment` / C++ 局部数组）：整个数组降到 local memory。
- 2b 的前提：`NPAIR % 32 == 0`；`32 * j + lane` 是 pair 下标不是元素下标；标量向量随 stage/slot 轮转时 staging 必须留在循环体内；整 warp 都在场（发散谓词里要自己收窄 membermask）。广播轴在 M 轴时用行提升，不要用 shfl。
- 打包后还需按行修正时「修正 fp32 源再重新打包」，不要在已作 wgmma A 操作数的 fragment 上原位乘；孤立探针的 `no_spill` 不能迁移到真实 kernel。
- 腾出的瞬时寄存器抵不了驻留量：按峰值记账，不按个数。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cfrag_fused_pack_liveness.md`（Apache-2.0）。条目的认证状态：机制 1/2/3 与 2b 均为 GPU 探针验证通过（`PROBE PASS max_diff=0.0`）；「只建第二视图不做 RMW」一档未单独测量（待查）；条目撤回了自己早先「逐元素取标量与读侧量无因果」的说法。
