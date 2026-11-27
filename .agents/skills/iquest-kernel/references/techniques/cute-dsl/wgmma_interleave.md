<!-- tags: attention, gemm; symptoms: sync-stall; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# wgmma_interleave：同一 warpgroup 里两组互相依赖的 WGMMA 交错在飞（分级 `wait_group` + 跨迭代携带的寄存器 fragment）

**适用** 主循环形如 `S_i = GEMM1(i)` → `P_i = f(S_i)`（寄存器逐元素 + 精度转换）→ `O += GEMM2(P_{i-1})`，GEMM2 的 A 操作数在寄存器里（RS 形式）——即 attention 的 QK → softmax → PV。
**SM90** 需 sm_90a：WGMMA 的 commit 组与 `wait_group(N)` 是 SM90 的异步模型。

## 症状
顺序版「发射-等待-发射-等待」正确，但寄存器段（f 变换）期间张量核空闲；SASS 里每条链后都是 `WARPGROUP.DEPBAR.LE gsb0, 0x0`，没有 `LE 0x1`。

## 做法
剥成三段：前导（同步产出第一个被携带的 fragment）→ 动态稳态循环（每趟一个 GEMM1 commit + 一个 GEMM2 commit + 分级等待）→ 尾声（最后一个 GEMM2）。所有 fragment / 视图在循环外分配一次，循环体只做原地读写。

```python
# ===== setup: everything allocated/bound only once =====
tOrP = wg_2.make_fragment_A(wg_2.partition_shape_A((TILE_M, TILE_N)))  # carried
tiled_mma_1.set(warpgroup.Field.ACCUMULATE, True)       # preset once
tiled_mma_2.set(warpgroup.Field.ACCUMULATE, True)
P_PAIRS = cute.size(tOrP) // 2
p_src_pairs = cute.make_tensor(acc_s.iterator, cute.make_layout((2, P_PAIRS)))
p_dst_pairs = cute.make_tensor(tOrP.iterator, cute.make_layout((2, P_PAIRS)))
acc_o.fill(0.0)

# ===== steady-state loop: two groups in flight per body =====
for it in cutlass.range(n_blocks - 1):                  # runtime trip count
    blk = n_blocks - 2 - it                             # body-local Int32
    vblk = blk + 1                                      # GEMM2 consumes the previous iteration's stage
    # (1) commit GEMM1(blk), no wait
    acc_s.fill(0.0)
    warpgroup.fence()
    for kb in cutlass.range_constexpr(g1_kblocks):
        cute.gemm(tiled_mma_1, acc_s, tSrA[(None, None, kb)],
                  tSrB[(None, None, kb, blk)], acc_s)
    warpgroup.commit_group()
    # (2) commit GEMM2(previous iteration), no wait -- reads the carried tOrP, writes acc_o
    warpgroup.fence()                                   # fence even when a group is in flight
    for kv in cutlass.range_constexpr(g2_kblocks):
        cute.gemm(tiled_mma_2, acc_o, tOrP[(None, None, kv)],
                  tOrVt[(None, None, kv, vblk)], acc_o)
    warpgroup.commit_group()
    # (3) graded wait: GEMM1 retires (the oldest group), GEMM2 stays in flight
    warpgroup.wait_group(1)
    # register transform f(acc_s) -- overlaps the in-flight GEMM2; must not touch acc_o / tOrP here
    # (4) drain GEMM2; only after this may acc_o be changed and tOrP overwritten
    warpgroup.wait_group(0)
    for j1 in cutlass.range_constexpr(P_PAIRS):         # f32->bf16 overwrites the carried fragment
        pv2 = cute.arch.cvt_f32x2_bf16x2(p_src_pairs[(None, j1)].load())
        p_dst_pairs[(None, j1)].store(cute.TensorSSA(pv2, (2,), cutlass.BFloat16))
```

前导与尾声各是一条同步链（`fence` → gemm → `commit_group` → `wait_group(0)`）。GEMM1 的 C-fragment 与 GEMM2 的 A-fragment 对 (M,N) 的线程归属相同，所以可以经同一 iterator 线性重解释、成对转换，不经 smem。

## 判据
条目没有给 SASS 计数。按同目录 `wgmma_deferred_wait` 的口径：循环区域的 `WARPGROUP.DEPBAR` 立即数直方图里应同时有一个 `LE 0x1` 和一个 `LE 0x0`；回边前是 `wait_group(0)`，循环头没有在飞的组。

## 上游数字
没有计时认证。只有正确性：单 kernel、3 个 stage、运行时次数和 stage 下标，小整数输入对精确 fp32 参考，tol=0。

## 陷阱
- `wait_group(N)` 按 commit 顺序退役最老的组；被携带的 `tOrP` 和 `acc_o` 在 commit 之后、`wait_group(0)` 之前不能读写（静默错值）。
- 动态循环体里不要 `cute.make_fragment`、不要 `cute.make_mma_atom`、不要在共享的 tiled_mma 上 `set(...)`（`operand #0 does not dominate this use`）；清零用 `acc.fill(0.0)`。
- 循环外绑定过的 tensor / fragment / 视图 / atom 名字在循环体里再赋值，trace 期直接报错；分段操作数在 `cute.gemm` 调用里用 4-mode 下标原地切片 `frag[(None, None, kb, stage)]`。
- 不剥离的「单循环 + 加零的假 GEMM2」形式未验证，不要用。条目里的 `cute.make_fragment` 在较新的 DSL 版本里已改名 `cute.make_rmem_tensor`（见 `wgmma_cfrag_publish_stsm`）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_interleave.md`（Apache-2.0）。条目的认证状态：GPU 认证（认证探针的 `a` 档，正确性）；循环体各写法由另外的 GPU 探针和顺序主循环对照验证；探针未随条目发布。条目未写 DSL 版本。
