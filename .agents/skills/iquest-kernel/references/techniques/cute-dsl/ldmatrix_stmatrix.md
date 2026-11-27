<!-- tags: gemm, attention; symptoms: smem-conflict, spill; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# ldmatrix_stmatrix：16-bit smem 面与 MMA 片段之间只用 `ldmatrix` / `stmatrix`（LDSM / STSM）搬运，不逐元素 LDS/STS

**适用** f16 / bf16 的 smem 面要按某个 tiled MMA 的片段顺序读进寄存器（喂 A/B，或与累加器逐元素对齐做减法、乘系数），或把 warp 级 `mma.sync` 的 C 片段窄化后写回。
**SM90** 可用：`ldmatrix` / `stmatrix` 是 warp 级指令；条目中读成 WGMMA C 片段顺序的部分需 sm_90a。

## 症状
- 源码按坐标逐元素 `sX[(m, n)]` 读写面（甚至带 `if m >= n` 结构掩码）。
- SASS：该段里非 `.128` 的 `LDS`/`STS` 和 `IMAD`/`LEA`/`ISETP` 居前，`LDSM`/`STSM` 缺席；每元素 4–6 条整数地址指令 + 一条 16-bit `LDS`，指令数约为矩阵路径的 3 倍。
- 片段活跃区间被 gather 循环拉长 → 出现 `LDL`/`STL`，且 load 远多于 store（比值约等于循环趟数）。
- 构建期 `make_tiled_copy_C_atom(LdMatrix…)` 在 `retile` 报形状不匹配，于是「退回逐元素」——构造器选错了。

## 做法
每个寻址 lane 交出**一行 8 个连续 16-bit 元素**（16 B）；成员只由「面上哪个 mode 连续」决定（按**分配时**的布局查表，`cute.select` 换 mode 不改变连续 mode）：

| 片段 | 逻辑形状 | 面上连续 mode | 成员 | PTX | SASS |
|---|---|---|---|---|---|
| A | (M, K) | K | `LdMatrix8x8x16bOp(False, n)` | `ldmatrix…x{n}` | `LDSM.16.M88.{n}` |
| A | (M, K) | M | `LdMatrix8x8x16bOp(True, n)` | `.trans` | `LDSM.16.MT88.{n}` |
| B | (N, K) | K | `LdMatrix8x8x16bOp(False, n)` | 无 `.trans` | `LDSM.16.M88.{n}` |
| B | (N, K) | N | `LdMatrix8x8x16bOp(True, n)` | `.trans` | `LDSM.16.MT88.{n}` |
| C 读 | (M, N) | N / M | `LdMatrix8x8x16bOp(False / True, 4)` | 无 / `.trans` | `LDSM.16.M88.4` / `MT88.4` |
| C 写 | (M, N) | N / M | `StMatrix8x8x16bOp(False / True, n)` | 无 / `.trans` | `STSM.16.M88.{n}` / `MT88.{n}` |

`num_matrices` = tiler 元素数 ÷ 64：`m16n8k16` 的 A `(16,16)`→4，B `(8,16)`→2，C `(16,8)`→2；WGMMA 的 C tile 恒为 4。

```python
mma = cute.make_tiled_mma(warp.MmaF16BF16Op(F16, F32, (16, 8, 16)), (1, 1, 1))
tcA = cute.make_tiled_copy_A(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, n_mat(tM, tK)), F16), mma)
tcB = cute.make_tiled_copy_B(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(True,  n_mat(tN, tK)), F16), mma)
tcC = cute.make_tiled_copy_C(cute.make_copy_atom(warp.StMatrix8x8x16bOp(False, n_mat(tM, tN)), F16), mma)
# kernel 内（warp 级 MMA 用 lane，不是 tidx）
thr = mma.get_slice(lane)
frA = thr.make_fragment_A(thr.partition_A(blkA))
frB = thr.make_fragment_B(thr.partition_B(Bt))
cute.copy(tcA, tcA.get_slice(lane).partition_S(blkA), tcA.get_slice(lane).retile(frA))  # LDSM   ×1 (x4)
cute.copy(tcB, tcB.get_slice(lane).partition_S(Bt),   tcB.get_slice(lane).retile(frB))  # LDSM.T ×2 (x2)
cA = thr.partition_A(cute.make_identity_tensor((16, 16)))
for i in cutlass.range_constexpr(cute.size(cA)):
    m, k = cA[i]
    if m < k: frA[i] = F16(0.0)              # 结构掩码在寄存器里按坐标图做
acc = cute.make_rmem_tensor(thr.partition_shape_C((16, 16)), F32)
acc.fill(0.0)
cute.gemm(mma, acc, frA, frB, acc)
c16 = cute.make_fragment_like(acc, F16)
for i in cutlass.range_constexpr(cute.size(acc)):
    c16[i] = F16(acc[i])
cute.copy(tcC, tcC.get_slice(lane).retile(c16), tcC.get_slice(lane).partition_D(blkO))   # STSM ×2
```

读成 C 片段顺序：`cute.make_tiled_copy_C(cute.make_copy_atom(warp.LdMatrix8x8x16bOp(True, 4), BF16), mma)`，`rV[i]` 与同一 `mma` 的累加器 `acc[i]` 指向同一 `(m, n)`。64×64 的 WGMMA C 片段（128 线程）里一个线程的 32 个元素只落在 **2 行**、16 个不同列上，行由 `(i // 2) % 2` 选择，所以按行的标量因子每线程每 tile 只需取 2 次。派生面 `dst[m,n] = f_m · src[m,n]` 走 `LDSM → FMUL → F2FP → STSM`。条目没有给 CUDA C++ 写法（PTX 指令名即 `ldmatrix` / `stmatrix`）。

## 判据
- PTX 普查：`re.findall(r"ldmatrix[^;\n]*", ptx)` / `stmatrix`，条数 > 0 且 `.trans` 的分布符合上表；SASS 名为 `LDSM.16.M88.{n}` / `LDSM.16.MT88.{n}` / `STSM.16.M88.{n}` / `STSM.16.MT88.{n}`。
- 数值判据对成员选错是盲的（标量路径数值也对）：用非对称小整数图样（`((r + 3c) % 7) − 3`）跑一次，`max_diff == 0`。
- `LDL`/`STL` 归零。

## 上游数字
- 一次 KEEP：某 elementwise 段的全部非累加器操作数（5 个读点 + 2 个派生面 + 行因子外提，一个提交）从标量 `LDS`/`STS` 改成矩阵路径，gate 2.2002 → 1.2093 ms（−45.04%）；三项捆绑、不可分离，是「每个操作数都走子字标量 LDS + swizzle 地址运算」那棵树的价格。
- A 片段读入的 atom 从 `CopyUniversalOp` 换成 `LdMatrix8x8x16bOp(False, 4)`：每线程每 tile 32 条标量 `LDS` ↔ 8 条 `LDSM.x4`，并去掉 5 `LDL` + 5 `STL`；一棵树上 −1.39%（0.2183 → 0.21298 ms），同 kernel 后来的树上符号**翻转**（标量形式快 1.17%）。
- cutlass-dsl 4.6.1；条目未写明 GPU 型号。

## 陷阱
1. 读整个 C 片段用 `make_tiled_copy_C(atom, tiled_mma)`，不是 `make_tiled_copy_C_atom` + `make_tiled_copy_D`；后者报错出在 `retile`，真因是构造器。
2. 成员选错是静默的：验证器只查对齐和 16 B 行连续，不查 `transpose` 布尔值；编译通过，搬的是转置数据。
3. 掩码 / 逐元素运算作用在已读入的片段上，不要写成 smem 侧的谓词化读（`x = 0; if m >= k: x = sF[(m, k)]` 会退化成谓词化子字 `LDS`）。排除区可能非有限时掩码用 select，不用乘法（`inf * 0 = NaN`）。
4. WGMMA C 片段的 slice 下标是 warpgroup 线程号，warp 级 MMA 是 `lane_idx()`，tiled MMA 与 tiled copy 两个 `get_slice` 必须传同一个；切子块后重标 mode 要补 `iterator.align(16)`；未 swizzle 的 8×8 tile 面对两种成员都无冲突，不要再加 swizzle。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ldmatrix_stmatrix.md`（Apache-2.0）。条目的认证状态：✅ GPU 认证——R1–R3 `PROBE PASS max_diff=0.0`、C1–C3 PTX 普查通过，六项全过；§4 由第二个探针认证（四项数值 + 一项普查）；atom 互换的读数为 ✅ KEEP-certified。认证所用 DSL 为 cutlass-dsl 4.6.1，探针未随发布。
