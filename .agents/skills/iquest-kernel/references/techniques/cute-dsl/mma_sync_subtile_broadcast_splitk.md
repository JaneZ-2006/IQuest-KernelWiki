<!-- tags: gemm; symptoms: sync-stall, smem-conflict; sm90: yes; evidence: static; bound: compute; role: starter; needs: none; h20: untested -->
# mma_sync_subtile_broadcast_splitk：warp 级 `mma.sync` 喂不足 16 行的操作数用 stride-0 广播视图；warp 对的 split-K 部分和经 smem 两道 barrier 归并

**适用** 小块两步 GEMM 链（典型：分块三角求逆的一层，算 −D⁻¹·C·A⁻¹，块边长 h 逐层 8 → 16 → 32）：最小层的 A 操作数只有 8 行（小于 `m16n8k*` 的 M=16 atom），最大层一条输出带由两个 warp 分担。
**SM90** 可用：只用 warp 级 `mma.sync`、`ldmatrix` / `stmatrix`、具名 `bar.sync`。

## 症状
- 源码里有**为填满 atom 而造数据**的代码：在寄存器里生成单位阵行补到 M=16（`if ml < h: x = 1 if ml == kx else 0`）。
- GEMM1 与 GEMM2 之间有 STSM → barrier → LDSM 的往返，而两步的 M 相同、第二步的 K 等于第一步的 N（本可直接串接）。
- SASS：该段 `HMMA` 条数约为 `M_rest × N_rest × K_rest` 之和的 2–3 倍；`bar.sync` 超过每层 2–3 条。

## 做法
1. **stride-0 广播视图**：把 (8, K) 的 smem 块包成 ((8, 2), K) 的 16 行视图，第 8..15 行是第 0..7 行的别名，不搬字节。
2. **整个 partition 照常拷贝**：copy atom 取 1 个 8×8 矩阵（`num_matrices=1`），第二条 `LDSM.x1` 经 stride-0 重读第 0..7 行；累加器第 8..15 行是前 8 行的逐位副本，不需要掩码。写回同理，第二条 `STSM.x1` 把相同的值落到相同的 8 行。
3. GEMM1 的 fp32 累加器就地窄化成 GEMM2 的 f16 A 片段（不经 smem、不要 barrier）。
4. **split-K 归并**：两个 warp 各算一半 K，barrier → x=0 的 warp `stmatrix` 写部分和 → barrier → x=1 的 warp 用 **C 片段顺序的 `ldmatrix`** 读回、逐元素相加、`stmatrix` 写回。

```python
def bcast_m(t, reps):
    """(h, K) block -> stride-0 M-broadcast view ((h, reps), K); bytes untouched."""
    return cute.make_tensor(
        t.iterator.align(16),
        cute.make_layout(((cute.size(t, mode=[0]), reps), cute.size(t, mode=[1])),
                         stride=((t.layout.stride[0], 0), t.layout.stride[1])))

mma = cute.make_tiled_mma(warp.MmaF16BF16Op(F16, F32, (16, 8, 8)), (1, 1, 1))
tcA = cute.make_tiled_copy_A(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 1), F16), mma)
tcC = cute.make_tiled_copy_C(cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, 1), F16), mma)
sXb, sOb = bcast_m(sX, 2), bcast_m(sO, 2)   # 16-row views, rows 8..15 alias rows 0..7
frX = thr.make_fragment_A(thr.partition_A(sXb))            # ((2,2),1,1): 16-row A fragment
cute.copy(tcA, thrA.partition_S(sXb), thrA.retile(frX))     # whole partition: two LDSM.x1
...
cute.copy(tcC, thrC.retile(c16), thrC.partition_D(sOb))    # whole partition: two STSM.x1

# h = 32 的归并（tcCst = StMatrix8x8x16bOp(False, 2)，tcCld = LdMatrix8x8x16bOp(False, 2)，均 make_tiled_copy_C）
cute.arch.barrier(barrier_id=BAR_ID, number_of_threads=128)   # everyone has finished reading Y/W (Z overwrites Y)
if x == 0:
    cute.copy(tcCst, src, dst)                                # STSM: x=0's partial sum
cute.arch.barrier(barrier_id=BAR_ID, number_of_threads=128)   # partial sum visible to the partner
if x == 1:
    red = cute.make_fragment_like(c16)
    cute.copy(tcCld, thrL.partition_S(Oy), thrL.retile(red))  # LDSM reads back in C-fragment order
    for i in cutlass.range_constexpr(cute.size(c16)):
        c16[i] = c16[i] + red[i]
    cute.copy(tcCst, src, dst)                                # STSM: the reduced strip
```

h = 16 层两者都不需要（一个 warp 正好一个 16 行 atom）。条目没有给 CUDA C++ 写法；对应 PTX 是 `mma.sync.aligned.m16n8k8` / `m16n8k16`、`ldmatrix`、`stmatrix`、`bar.sync`。

## 判据
- PTX 普查：h=8 层出现 `ldmatrix`（非 `.trans` 与 `.trans` 都有）、`stmatrix`、`mma.sync.aligned.m16n8k8` ≥ 2；h=32 层 `mma.sync.aligned.m16n8k16` ≥ 6、`bar.sync` ≥ 3。
- SASS：`HMMA` 条数 ≈ 各层 `M_rest × N_rest × K_rest` 之和（h=8：2 条 `1688`；h=16：2 + 2 条 `16816`；h=32：每 warp 2 + 4 条 `16816`）；该段 `BAR.SYNC` ≤ 每层 3 条。
- 数值用小整数（乘积在 f16/fp32 中精确），`max_diff == 0`。

## 上游数字
没有计时认证。条目只给了定性代价：补单位阵的做法 `HMMA` 条数约 3 倍、每层多 2–4 次会合、每层延迟数倍；探针认证的是数值与 PTX 普查。

## 陷阱
1. 不要用整数下标去掉 atom 重复子 mode 来「只搬 slice 0」：`cute.copy` 报 `expects same size in rank 0 but got srcShape: (8,(1,1)) and dstShape: (2,(1,1))`。`num_matrices=2`（`LDSM.x2` / `STSM.x2`）的写法不在认证范围内。
2. 广播视图的 `iterator.align(16)` 不能省（`ldmatrix` 验证器要 16 B 对齐）。
3. 归并的两道 barrier 各有理由、都不能省：第一道防止输出带覆盖别的 warp 还没读完的 B 操作数区（省掉后静默出错、依赖调度、间歇性）；第二道保证 x=0 的 STSM 对 x=1 可见。barrier id 不要用 0（那是 `sync_threads` 的 CTA barrier）。
4. 归并读侧必须用 `make_tiled_copy_C(LdMatrix…)`，不是 `make_tiled_copy_A`，读回的寄存器才与 `c16[i]` 逐下标对齐；`x == 0` 分支来自 `warp_idx()`，是运行期 warp 一致分支，不能写成 `const_expr`。

来源：ForgeKernel `hw_kb/cutedsl/sm90/mma_sync_subtile_broadcast_splitk.md`（Apache-2.0）。条目的认证状态：GPU 探针认证——两项数值契约 R1（h=8）/ R2（h=32）与两项 PTX 普查契约 C1/C2，结论行记在其 `index.md`；API 符号取自 cutlass-dsl 4.6.1，探针未随发布。
