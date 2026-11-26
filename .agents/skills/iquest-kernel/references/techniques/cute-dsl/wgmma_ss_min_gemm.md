<!-- tags: gemm, attention; symptoms: none; sm90: sm_90a; evidence: static; bound: compute; role: starter; needs: none; h20: untested -->
# wgmma_ss_min_gemm：不带 TMA / mbarrier 的最小 bf16 WGMMA SS GEMM（含 swizzled smem 布局的构造）

**适用** 想先把「GEMM 数学路径」单独跑通再接数据搬运流水；或只需要 swizzled smem 布局的构造配方。A、B 都在 smem，fp32 累加。
**SM90** 需 sm_90a：WGMMA（atom 的 M 固定 64，由 4 个连续 warp 的 warpgroup 发射）。

## 症状
- WGMMA 结果全 0 或垃圾、没有报错：多半是缺 async-proxy fence。
- 卡在 `cute.gemm` / `partition_A/B` / fragment 形状上，需要一个没有流水状态机的最小复现。
- 从寄存器 / SASS / launch 轨迹看不出来（SASS 里没有 `HGMMA` 说明 WGMMA 根本没生成）。

## 做法
`C = A @ Bᵀ`，A `(M, K)`、B `(N, K)` 都是 bf16 k-major，tile = (128, 128, 128)，256 线程（2 个 warpgroup）。

```python
TILE_M, TILE_N, TILE_K = 128, 128, 128
NUM_WG = TILE_M // 64          # the WGMMA atom M-mode is always 64
NUM_THREADS = NUM_WG * 128     # 256
tiled_mma = sm90_utils.make_trivial_tiled_mma(
    cutlass.BFloat16, cutlass.BFloat16,
    warpgroup.OperandMajorMode.K,   # A k-major
    warpgroup.OperandMajorMode.K,   # B k-major
    cutlass.Float32,
    atom_layout_mnk=(NUM_WG, 1, 1),  # stack atoms along M, do not widen the atom
    tiler_mn=(64, TILE_N),
)
smem_atom = warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, cutlass.BFloat16, TILE_K),
    cutlass.BFloat16)
sA_layout = cute.tile_to_shape(smem_atom, (TILE_M, TILE_K), order=(0, 1))
sB_layout = cute.tile_to_shape(smem_atom, (TILE_N, TILE_K), order=(0, 1))
```

kernel 侧：填 smem → fence → WGMMA → 写回。

```python
sA = storage.sA.get_tensor(sA_layout.outer, swizzle=sA_layout.inner)
sB = storage.sB.get_tensor(sB_layout.outer, swizzle=sB_layout.inner)
for i in cutlass.range_constexpr((TILE_M * TILE_K) // NUM_THREADS):
    e = i * NUM_THREADS + tidx
    sA[(e % TILE_M, e // TILE_M)] = gA[(e % TILE_M, e // TILE_M)]
# (sB likewise)
cute.arch.fence_view_async_shared()
cute.arch.sync_threads()

warp_group_idx = cute.arch.make_warp_uniform(tidx // 128)
wg_layout = cute.make_layout(NUM_WG, stride=128)
wg_mma = tiled_mma.get_slice(wg_layout(warp_group_idx))
tSrA = wg_mma.make_fragment_A(wg_mma.partition_A(sA))
tSrB = wg_mma.make_fragment_B(wg_mma.partition_B(sB))
acc = cute.make_fragment(
    wg_mma.partition_shape_C((TILE_M, TILE_N)), cutlass.Float32)

warpgroup.fence()
mma_atom = cute.make_mma_atom(tiled_mma.op)
mma_atom.set(warpgroup.Field.ACCUMULATE, False)      # first k-block does the zero-init
for kb in cutlass.range_constexpr(cute.size(tSrA.shape[2])):
    cute.gemm(mma_atom, acc, tSrA[None, None, kb], tSrB[None, None, kb], acc)
    mma_atom.set(warpgroup.Field.ACCUMULATE, True)
warpgroup.commit_group()
warpgroup.wait_group(0)

thr_mma = tiled_mma.get_slice(tidx)
tCgC = thr_mma.partition_C(gC)
for i in cutlass.range_constexpr(cute.size(acc)):
    tCgC[i] = acc[i]
```

launch：`kernel(...).launch(grid=[M//TILE_M, N//TILE_N, 1], block=[NUM_THREADS, 1, 1])`。协作式逐元素填充和逐元素写回是探针级写法，生产用 TMA / cp.async 与专门的 epilogue。

## 判据
条目没有给 SASS 计数。数值上对精确 fp32 参考比较（bf16 整数输入），并用 NaN 预填抓未覆盖的坐标；bf16 k-major 的 atom K = 16，TILE_K=128 时 `cute.size(tSrA.shape[2])` = 8 个 k-block。

## 上游数字
没有计时认证。只有正确性探针（2×2 的 CTA tile 网格）。

## 陷阱
- generic store 写 smem 之后、WGMMA 读之前必须 `cute.arch.fence_view_async_shared()` + barrier（全 CTA 写入用 `sync_threads()`）；缺了不报错，结果是 0 / 垃圾。用 TMA 填 smem 则不需要这个 fence。
- 不要在循环里直接对 tiled_mma `set(ACCUMULATE, ...)`（`operand #0 does not dominate this use`）；新建 `cute.make_mma_atom(tiled_mma.op)`，把 atom 传给 `cute.gemm`。
- A/B 的 SS fragment 按 **warpgroup 首线程**切片，C 累加器 / 写回按**线程**切片（`get_slice(tidx)`）。
- 不要手写平布局（如 `(128,128):(128,1)`）喂给 WGMMA：SS descriptor 要求 core-matrix 结构；swizzle 级别由 `get_smem_layout_atom` 第三个参数（major 方向元素数）决定，bf16×128 → 128B swizzle。swizzled smem 始终用逻辑坐标寻址。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_ss_min_gemm.md`（Apache-2.0）。条目的认证状态：GPU 探针认证（正确性；探针未随条目发布）。条目未写 DSL 版本；其中的 `cute.make_fragment` 在较新版本里改名为 `cute.make_rmem_tensor`。
