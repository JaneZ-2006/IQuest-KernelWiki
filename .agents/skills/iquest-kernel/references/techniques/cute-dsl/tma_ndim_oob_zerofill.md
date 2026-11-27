<!-- tags: stencil, gemm; symptoms: smem-conflict, sync-stall; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# tma_ndim_oob_zerofill：多维 TMA `.tile` 描述符逐轴越界填零——滑窗的 halo 交给硬件，consumer 不写 mask

**适用** 从 N 维张量按滑动窗口取 tile（卷积 / stencil 类 implicit GEMM），越界位置应为 0，且已经在用 TMA 载入。是 `tma_im2col` 在老版本 DSL（条目：4.4.2）上的替代。
**SM90** 可用：TMA 描述符对每一维独立做边界检查是 TMA 单元行为，条目在 H100 上认证。

## 症状
把 `(n,h,w)` 先**展平**成一维 `M`，再按标量像素偏移 `(r-pad)*W + (s-pad)` 平移原点：
- 整个像素出张量（`M < 0` 或 `M >= N*H*W`）仍被硬件填零；
- 只越出当前行（`w < 0` 或 `w >= W`）会落到**相邻行的有效像素**上，被当真数据读进来——描述符看不见，只能在 consumer 侧 mask 成 0（主循环里多一次 smem 写 + 一次汇合，bank conflict 随主循环参数漂移）。

## 做法
不要展平：每个空间轴各占一个描述符维（`(N,H,W,C)` rank-4），**逐轴**平移原点。

```python
# order 是「各 mode 的 stride 次序，0 最快」，stage 必须最慢
staged = cute.make_ordered_layout((1, BH, BW, BK, STAGE), order=(3, 2, 1, 0, 4))
one    = cute.slice_(staged, (None, None, None, None, 0))   # one coordinate per mode
tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
    cpasync.CopyBulkTensorTileG2SOp(), mA,      # mA is the rank-4 view of (N,H,W,C)
    one, (1, BH, BW, BK))                       # cta_tiler has the same shape as the box

for r in range(R):
  for s in range(S):
    gA = cute.local_tile(
        cute.domain_offset((0, r - pad, s - pad, 0), tma_tensor),
        (1, BH, BW, BK), (n, hb, wb, 0))        # all coordinates pinned -> no rest mode
    tAsA, tAgA = cpasync.tma_partition(
        tma_atom, 0, cute.make_layout(1),
        cute.group_modes(sA, 0, 4), cute.group_modes(gA, 0, 4))
    cute.copy(tma_atom, tAgA, tAsA[(None, pstate.index)],
              tma_bar_ptr=pipe.producer_get_barrier(pstate))
```

条目只给 CuTe DSL 写法，未给 CUDA C++ 封装名；机制（rank-4 描述符 + 带符号的逐轴坐标）与语言无关。

## 判据
打印坐标张量，看 H 和 W 是否共用一个描述符轴（`x@b` 的 `b` 是轴号）：

```python
print(cute_core.pretty_str(tma_tensor.layout))
# BH=4, BW=4 (< H,W):  (4,8,8,64):(1@2,1@1,64@0,1@0)   <- N@2  H@1  W@0  C@0 ✅
# BW == W       :      (4,8,8,64):(1@2,?@1,?@1,1@0)    <- H and W are both @1  ❌
```

W 与 C 合并无害（box 总是覆盖整个 C）；W 与 H 合并致命。端到端：全部 tap、consumer 无 mask 时与零填充参考一致，且参考中 halo 占比要足够（条目断言 > 5%）。

## 上游数字
没有计时认证。H100 正确性探针：形状 `N=4 C=64 H=W=8 R=S=3 pad=1`，box `(1,4,4,64)`，16 个 CTA；中心 tap `max_diff=0.0`，全部 9 个 tap `max_diff=0.0`，参考中 21.0% 是硬件填零的 halo。

## 陷阱
- **box 覆盖整个轴 → 该轴被合并，边界检查消失**。`BW == W` 时 W 与 H 合法地并成一轴，编译运行照常，只有 halo 悄悄读到邻行真数据。保持 `BW < W`（必要时 `BH < H`）。
- `order` 写反（如 `(4,3,2,1,0)`）会让 stage 成为最快 mode，`make_tiled_tma_atom` **直接 abort 进程（signal 6）**，不是 Python 异常。
- `domain_offset` 的偏移可为负，必须逐轴给 `(0, dh, dw, 0)`；合成一个标量就回到展平写法。`group_modes` 两侧都要把 box 的全部 mode 归到第一维（rank-4 是 `group_modes(t, 0, 4)`）。
- 代价是结构性的：M 方向的 tile 从「一段连续像素」变成「`(BH,BW)` 矩形」，`BM = BH*BW`。consumer 侧不要再加 mask。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tma_ndim_oob_zerofill.md`（Apache-2.0）。条目的认证状态：H100 GPU 探针三条合同全过（探针未随发布）；写于 nvidia-cutlass-dsl 4.4.2，条目建议能切到 DSL ≥ 4.6 时优先用硬件 im2col。
