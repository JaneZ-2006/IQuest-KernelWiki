<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# ldmatrix_wideK_conflict_free_face：宽 K 的 16-bit 操作数面用 K_SW128 swizzle（或奇数倍 16 B 行距）使 `ldmatrix` 每个相位无 bank 冲突

**适用** K 连续的 16-bit 操作数面 `(M, K)`，由 `cp.async` 写入、warp 级 `ldmatrix` 读出喂 `mma.sync`，且 `K × 2 B` 是 128 B 的整数倍（K = 64 / 128 / 192 / 256 …）。
**SM90** 可用：`ldmatrix`、`cp.async`、`mma.sync m16n8k16` 都可用，条目在 H100 上落地。

## 症状
- 源码里操作数面是平坦布局 `cute.make_layout((M, K), stride=(K, 1))`（C++ 里即 `smem[row * K + col]`），行距 128 / 256 / 512 B，读侧是 `LDSM`。
- 数值全对；寄存器、grid、block、DRAM 字节都正常，但很慢。条目的 NCU 表现（我们拿不到）：`bankconf_ld` 高一到两个数量级，`mio_throttle` + `short_scoreboard` 占 stall 过半，`tensor%` 掉到个位数。
- 只能从布局静态判断：行距 P 满足 `P/16` 为偶数（尤其 8 的倍数）就该怀疑。

## 做法
smem 是 32 bank × 4 B。`ldmatrix` 的一个 8×8 相位由 8 个 lane 各给一个行地址、各取 16 B。把 smem 切成 16 B chunk，`q = 字节地址 / 16`；一个 wavefront 内 8 个 chunk 无冲突 ⇔ `q mod 8` 两两不同。平坦面第 i 行第 c 个 chunk 的 `q = i·(P/16) + c`：

| 行距 P | P/16 | `q mod 8`（i = 0..7） | 冲突 |
|---|---|---|---|
| 128 / 256 / 512 B（K = 64 / 128 / 256） | 8 / 16 / 32 | 全相同 | **8 路** |
| 144 B（K = 64 + 8 pad） | 9（奇数） | 8 个不同 | 无（smem +12.5%） |
| 272 B（K = 128 + 8 pad） | 17（奇数） | 8 个不同 | 无（smem +6.25%） |
| 128 B + `K_SW128` | chunk 号 `⊕ (i mod 8)` | 8 个不同 | **无，零额外 smem** |

两条互斥的路：
- **padding**：行距改成 16 B 的**奇数倍**（K = 64 → 72，K = 128 → 136），两侧都不用 swizzle，`cp.async` 的 16 B 目的对齐仍成立。CUDA C++ 手写时这条最简单。
- **swizzle**（DSL）：面存成若干 128 B swizzle 盒子，读写代码与平坦面相同，只改布局构造与取视图的方式：

```python
atom = warpgroup.make_smem_layout_atom(warpgroup.SmemLayoutAtomKind.K_SW128, BF16)
face = cute.tile_to_shape(atom, (M, K), order=(0, 1))      # (M, K) logical face: NBOX (M, 64) boxes
w3 = cute.composition(face, cute.make_layout((M, BOX, NBOX), stride=(1, M, M * BOX)))   # write view (r, c%64, box)
a4 = cute.composition(face, cute.make_layout((16, 16, M // 16, K // 16),
                                             stride=(1, M, 16, 16 * M)))                # A sub-block view
b3 = cute.composition(face, cute.make_layout((M, 16, K // 16), stride=(1, M, 16 * M)))  # B sub-block view

@cute.struct
class SS:
    a: cute.struct.Align[cute.struct.MemRange[BF16, M * K], 1024]   # 1024 B alignment: the swizzle period
sA3 = st.a.get_tensor(w3.outer, swizzle=w3.inner)     # write view
sA4 = st.a.get_tensor(a4.outer, swizzle=a4.inner)     # read view, the same bytes
```

写侧认证的写法是每 8 个 lane 一组写盒内一行 128 B（`make_tiled_copy_tv(cp_atom, cute.make_layout(8), cute.make_layout(8))`）；读侧 `LdMatrix8x8x16bOp(False, 4)` / `(False, 2)` 按 k-block 取。手写地址的 XOR 形式条目只提到 `dl ^ ((dl >> 3) & 0x70)`（在其 `cp_async_predicated_zfill` 条目里），本条目未给 CUDA C++ 完整写法。

## 判据
- PTX 普查：`ldmatrix` 存在且无 `.trans`；`cp.async.cg.shared.global` 存在。
- smem 占用与平坦面**逐字节相同**（`cute.cosize(face) == M * K`）。
- 冲突数对正确性不可见；条目用 NCU 或「同一 kernel 两种面」的对照 kernel 计时验收。我们没有 NCU，只能用对照计时。

## 上游数字
- 认证探针（M = 64，K = 128，bf16，4 warp）：`bankconf_ld` 平坦 286720 → swizzle 0，`wavefronts_ld` 327680 → 40960，`ldsm` 指令数相同（18432）。
- 生产落地（H100 锁 1590 MHz，同作业配对）：0.4719 → 0.30229 ms（−35.9%），是整个架构行重开的读数，不是本条单独的份额。
- 被定价的是 **padding 形式**（`p1_pad`）：add +53.18% / remove −36.04%，独立杠杆。

## 陷阱
1. `composition` 的右操作数写在面的坐标空间里（「行步长 1、列步长 M」），不是内存步长；写成 `stride=(K,1,16*K,16)` 能编译、形状合法、数值错。
2. swizzle 周期 1024 B，`MemRange` 必须 `Align[..., 1024]`，否则整块错。`ComposedLayout` 不能整个传给 `get_tensor`（`TypeError("incompatible layout with swizzle")`），要 `.outer` + `swizzle=.inner`。
3. padding 与 swizzle 互斥，不要叠加；冲突分析对 `ldmatrix` 的转置 / 非转置成员相同，只由行距决定。
4. 8×8 tile 面读侧也无冲突，但同一行的 16 B chunk 相距 128 B，`cp.async` 按行写时冲突转移到写侧（条目的分析结论，未计数）；按行由 `cp.async` 喂的面用本条的 swizzle 面。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ldmatrix_wideK_conflict_free_face.md`（Apache-2.0）。条目的认证状态：✅ Verified，`PROBE PASS max_diff=0.0`（第 1 轮，R1 / R2 / R3 / C1 四项契约全过）；探针未随发布，条目未注明 DSL 版本。
