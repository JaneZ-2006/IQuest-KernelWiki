<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: yes; evidence: static; bound: compute; role: starter; needs: none; h20: untested -->
# warp_mma_f16：单 warp 的 fp16/bf16 张量核乘法（`mma.sync` m16n8k8 / m16n8k16），含链式 MMA 的寄存器内衔接

**适用** tile 的 M < 64，或一个 CTA 里各 warp 要各算一块互不相关的小矩阵；以及「MMA → 短逐元素段 → MMA」的链式数据流。
**SM90** 可用：`mma.sync.aligned` 是 warp 级同步指令，不需要 warpgroup、smem descriptor，也不需要 sm_90a。

## 症状
- 小矩阵段退化成标量 SIMT 循环 + fp16 smem 往返：SASS 按 opcode 统计的前几名是 `HADD2` / `FFMA` / `FMUL` / `LDS` / `STS` / `BSSY`，一条 `HMMA` 都没有；结果是对的，只是慢。
- 条目给的判别形态：`HMMA` 不在前八个指令族里，而 `HADD2 + LDS + STS + BSSY` 合计过半。

## 做法
对应的 PTX 指令是 `mma.sync.aligned`（`mma.m16n8k8` / `m16n8k16`）和 `ldmatrix`；条目只给了 CuTe DSL 写法。

```python
from cutlass.cute.nvgpu import warp          # <- warp level lives in this namespace
F16, F32 = cutlass.Float16, cutlass.Float32
# only two legal instruction shapes: (16,8,8) and (16,8,16).
op16 = warp.MmaF16BF16Op(F16, F32, (16, 8, 16))
mma = cute.make_tiled_mma(op16, (1, 1, 1))   # mma.size == 32

lane = cute.arch.lane_idx()                  # not thread_idx!
thr  = mma.get_slice(lane)
tA = thr.partition_A(sA)                     # -> (V, M_rest, K_rest)
tB = thr.partition_B(sB)                     # -> (V, N_rest, K_rest)
frA = thr.make_fragment_A(tA)
frB = thr.make_fragment_B(tB)
cute.autovec_copy(tA, frA)                   # layout-agnostic fallback s2r path
cute.autovec_copy(tB, frB)
acc = cute.make_rmem_tensor(thr.partition_shape_C((16, 16)), F32)
acc.fill(0.0)
cute.gemm(mma, acc, frA, frB, acc)           # D <- A@B^T_k + C, synchronous, no fence/commit
```

快路径用 `ldmatrix` 喂操作数：两个面都必须 **K 连续**（`stride=(K, 1)`），两边都 `transpose=False`，copy atom 必须由 tiled MMA 派生：

```python
def ldsm_atom(rows, cols):
    n = (rows * cols) // 64
    assert n in (1, 2, 4)
    return cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, n), F16)
tcA = cute.make_tiled_copy_A(
    ldsm_atom(mma.get_tile_size(0), mma.get_tile_size(2)), mma)
thrA = tcA.get_slice(lane)
cute.copy(tcA, thrA.partition_S(sA), thrA.retile(frA))
```

链式 MMA（上一步 fp32 累加器直接当下一步的 A，不经 smem）：同一 `m16n8k*` atom 的 C 映射和 A 映射把同一 `(row, column)` 交给同一 lane，只是分组不同（k16 时一个 A k-block = 2 个沿 N 相邻的累加器 tile）。条件：第二步 M 等于第一步 M，第二步 K 等于第一步 N，`n_rest` 能被 `ratio` 整除。

```python
opA = thr.make_fragment_A(thr.partition_shape_A((M, N)))
cv     = cute.size(acc1, mode=[0])
av     = cute.size(opA,  mode=[0])
ratio  = av // cv                        # k16 -> 2, k8 -> 1
m_rest = cute.size(acc1, mode=[1])
k_rest = cute.size(acc1, mode=[2]) // ratio
view = cute.make_tensor(
    opA.iterator,
    cute.make_layout((cv, m_rest, ratio, k_rest),
                     stride=(1, av, cv, av * m_rest)))
for i in cutlass.range_constexpr(cute.size(acc1)):
    view[i] = F16(acc1[i])
```

## 判据
- 静态 SASS：该 kernel 的 `HMMA` 条数 ≥ 链上的拍数（展开后每次 `cute.gemm` 的 `M_rest × N_rest × K_rest` 之和）。
- 构造后在 trace 期断言一次：对 32 个 lane，`tcA.get_slice(l).partition_D(identity)` 与 `mma.get_slice(l).partition_A(identity)` 逐元素相同（放在**不带装饰器**的普通函数里，用普通 `range`）。

## 上游数字
没有计时认证。条目只有正确性判定：六个探针 R0–R5，R1/R2 对同一参考 `max_diff=0`，R3 的 64 个映射全部一致。

## 陷阱
- `get_slice` 传 `thread_idx()` 时只有 warp 0 对，其余 warp **静默**算错；必须传 `lane_idx()`。
- `warp.MmaF16BF16Op`（3 个参数，M=16，32 线程）与 `warpgroup.MmaF16BF16Op`（WGMMA，6 个参数，M=64）同名不同物；`hopper_helpers.make_trivial_tiled_mma` 永远给不出 warp 级 MMA。
- 链式衔接不要写 `cute.make_tensor(new_frag.iterator, acc.layout)`：只在 `M_rest == 1` 时碰巧正确，M 为 32/64 时编译通过但写出垃圾。
- 没有 `ACCUMULATE` 开关，第一次 `cute.gemm` 前必须自己 `acc.fill(0.0)`；不要加 `fence` / `commit_group` / `wait_group`。`transpose` 布尔写反也能编译，搬的是转置数据。

来源：ForgeKernel `hw_kb/cutedsl/sm90/warp_mma_f16.md`（Apache-2.0）。条目的认证状态：各段都由 GPU 探针实际运行过（R0–R5 六项，各自单独编译、单独子进程），cutlass-dsl 4.6.1；探针本身未随条目发布。
