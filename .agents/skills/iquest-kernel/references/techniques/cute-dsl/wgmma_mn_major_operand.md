<!-- tags: gemm, attention; symptoms: none; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# wgmma_mn_major_operand：MN-major 的 WGMMA smem 操作数——一次分配，按 k-major 写，用转置视图按 MN-major 读

**适用** 同一块 smem 缓冲被两个**约化方向不同**的 GEMM 消费（一个沿连续方向约化，一个沿非连续方向），smem 预算放不下第二份转置拷贝；或缓冲由 TMA 落地（只能按 gmem 方向）。
**SM90** 需 sm_90a：WGMMA SS descriptor 的 major mode（`OperandMajorMode.K` / `MN`）是 SM90 WGMMA 的接口。

## 症状
- 给 `partition_B` / `make_fragment_B` 喂了「形状看着对」的布局，在**构建期报错**（形状不兼容 / 非法 descriptor），而不是数值错——这是 major mode 拼错的特征，不要去查 fence 或 accumulate。
- CuTe 的 SS 约定是 `C(M, N) += A(M, K) . B(N, K)`：K 方向连续叫 k-major，MN 方向连续叫 MN-major。
- 从寄存器 / SASS / launch 轨迹看不出来。

## 做法
1) tiled_mma 把 B 声明为 MN（布局必须真的是这个方向）：

```python
tiled_mma = sm90_utils.make_trivial_tiled_mma(
    cutlass.Float16, cutlass.Float16,
    warpgroup.OperandMajorMode.K,            # A k-major
    warpgroup.OperandMajorMode.MN,           # B MN-major  <-- the switch of this entry
    cutlass.Float32,
    atom_layout_mnk=(NUM_WG, 1, 1),
    tiler_mn=(64, N),
)
```

2) 写视图按生产者方向分配（普通 k-major 配方），读视图在**布局**上复合一个**平的**转置器：

```python
x_atom = warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(LayoutEnum.ROW_MAJOR, cutlass.Float16, N),
    cutlass.Float16)
sX_layout = cute.tile_to_shape(x_atom, (K, N), order=(0, 1))
# sXt[(n, k)] == sX[(k, n)], the bytes do not move.
sXt_layout = cute.composition(
    sX_layout, cute.make_layout((N, K), stride=(K, 1)))
```

stride 的推导：写出**写视图**定义域的 colex 线性下标，再按读视图的坐标顺序抄系数。带 stage 时 `sV (N, K, S)` 在 `(n, k, s)` 处是 `n + k*N + s*N*K`，转置器为 `cute.make_layout((K, N, S), stride=(N, 1, N*K))`。

3) kernel 侧对同一个 `MemRange` 调两次 `get_tensor`：

```python
sX = storage.sX.get_tensor(sX_layout.outer, swizzle=sX_layout.inner)
# ... cooperatively fill sX[(k, n)] ...
cute.arch.fence_view_async_shared()
cute.arch.sync_threads()
sXt = storage.sX.get_tensor(sXt_layout.outer, swizzle=sXt_layout.inner)
tSrB = wg_mma.make_fragment_B(wg_mma.partition_B(sXt))
```

swizzle 最后作用在线性下标上，`swizzle ∘ (layout ∘ T) == (swizzle ∘ layout) ∘ T`，所以不需要按 swizzle 级别重推偏移。

## 判据
条目没有 SASS 计数；验证只能比**数值**（方向写反也能构造出形状合法的视图）。用 `N != K` 的尺寸，并先跑一个两操作数都是 k-major 的对照（同尺寸、同 kernel 体）：对照过了才说明问题在 MN-major。

## 上游数字
没有计时认证。探针只有正确性：`PROBE PASS max_diff=0.0`（0 档 = 双 k-major 对照，A 档 = 一次分配 + 转置视图，两档走同一个 kernel 体）。

## 陷阱
- 转置器是平的 `make_layout` + 显式 colex stride，不是 `make_ordered_layout`；它只能当 composition 的右操作数，手写平布局直接喂给 `partition_B` 仍然禁止（SS descriptor 要求 core-matrix 结构）。
- `OperandMajorMode` 和实际布局必须一起改；只改一个会构建期报错或**静默错结果**。
- `get_tensor(layout, swizzle=...)`：传入 `ComposedLayout` 又传 `swizzle` 会 `TypeError("incompatible layout with swizzle")`；总是拆成 `.outer` + `swizzle=.inner`。
- 布局 / tiled_mma / `@cute.struct` 必须在 `@cute.jit` 内构建再作为参数传给 `@cute.kernel`；`SharedStorage` 的标注必须是 `cutlass.Constexpr[Callable]`；文件里不能有 `from __future__ import annotations`。连续方向的位宽决定 swizzle 级别（1024 → SW128 / 512 → SW64 / 256 → SW32），改 tile 尺寸后要重查。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_mn_major_operand.md`（Apache-2.0）。条目的认证状态：GPU 探针认证（`PROBE PASS max_diff=0.0`），基于 nvidia-cutlass-dsl 4.4.2；MN 原生分配（`LayoutEnum.COL_MAJOR` + `order=(1, 0)`）一路未经本条目认证。
