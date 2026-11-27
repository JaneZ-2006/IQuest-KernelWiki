<!-- tags: gemm; symptoms: spill, reg-pressure, smem-conflict, load-sink; sm90: yes; evidence: gain; bound: memory, compute; role: technique; needs: tensor-core; h20: untested -->
# tri_inverse_block_doubling：64×64 单位下三角块在 16-bit smem 面上就地求逆——对角 8×8 前代 + `mma.sync` 块倍增 8→16→32→64

**适用** 一个 128 线程的 warpgroup 持有 64×64 严格下三角矩阵 A（f32 C 片段），需要 `(I + A)^{-1}` 交给下游矩阵指令 / 描述符。推广：任何「长串行标量递推」能改写成分块公式时，把大部分工作量交给张量核。
**SM90** 可用：倍增层用的是 warp 级 `mma.sync`（`m16n8k8` / `m16n8k16`）、`ldmatrix` / `stmatrix`、`shfl.sync`、named `bar.sync`；条目在 sm90 树上 GPU 认证。示例的入口片段与 `K_SW128` 面来自 Hopper 的 WGMMA 辅助函数。

## 症状
- 实现是 `for r: for c<r: s += Float32(face[(r,c)]) * x[c]`（每线程一列、64 步 f32 标量前代）。
- SASS：该 warpgroup 里非 `.128` 的 `LDS` + `FFMA` 占前两位，`HMMA` 不存在；每块每线程 2016 条 `LDS` + 2016 条 `FFMA` 的真串行链 + 64 个常驻 f32 列值。
- spill ≠ 0，且是在为容纳 64 深的列而提高寄存器档位后出现的。

## 做法
分块三角求逆公式：`[[T11, 0], [A21, T22]]^{-1} = [[T11^{-1}, 0], [−T22^{-1}·A21·T11^{-1}, T22^{-1}]]`。块边长 h 每层翻倍，每层只算角块 `Z = −(T22 · A21) · T11`（两步 GEMM，此时 T11/T22 已是逆），就地落回 A21 的位置。

七段（静态计数）：
1. 入口：f32 C 片段 → fp16 → 面，`STSM.16.M88.4` ×4。
2. 对角：warp 0/1 做 8 个 8×8 块的转置方程回代（见 `tri_forward_subst_shfl`，NB=8）：`LDS.128` ×1、`SHFL` ×16、`FFMA` ×28、`STS.128` ×1。
3. h=8：4 个 warp 各一对，`LDSM.x1` ×2 + `LDSM.T.x1` ×2、`HMMA.1688` ×2、`STSM.x1` ×2。
4. h=16：warp 0/1，`LDSM.x4` ×1 + `LDSM.T.x2` ×4、`HMMA.16816` ×4、`STSM.x2` ×2。
5–6. h=32：2×2 warp 网格，GEMM1 的 N 切分 = GEMM2 的 K 切分，两道 barrier 的 smem 归约（x=0 先写，x=1 读、加、写）：`HMMA.16816` ×8。
7. 出口（可删）：按 C 片段顺序 `LDSM.x4` ×4 读回 → f32 逐元素 → 目标 16-bit 类型 → `STSM.16.M88.4` ×4 写回**同一批字节**。

关键写法：每层的 A / B / C / 广播操作数都是**同一个 `MemRange` 的不同读视图**，不做指针手术；内部按 fp16 算，进出按下游要的 16-bit 类型读写同一批字节：

```python
sF    = st.f.get_tensor(t_layout.outer, swizzle=sw, dtype=F16)     # internal read view
sFbf  = st.f.get_tensor(t_layout.outer, swizzle=sw)                # exit read view (bf16)
L_b8    = cute.make_layout(((8, 2), 8, 8, 8), stride=((64, 0), 1, 512, 8))   # ((m,rep),k,rb,cb)
L_t8    = cute.make_layout((8, 8, 8, 8),      stride=(1, 64, 8, 512))        # (n,k,cb,rb)
mma8 = cute.make_tiled_mma(warp.MmaF16BF16Op(F16, F32, (16, 8, 8)), (1, 1, 1))
cute.gemm(mma8, acc1, frA, frB1, acc1)                               # P = T22·A21
opA = chain(thr, acc1, 16, 8)                                        # C -> A, no smem
cute.gemm(mma8, acc2, opA, frB2, acc2)                               # Z = P·T11
```

GEMM1→GEMM2 之间不经 smem（累加器直接当 A 操作数）。段间 7 个 128 线程的 named barrier：`cute.arch.barrier(barrier_id=…, number_of_threads=128)`。

## 判据
PTX 计数下界（条目）：`ldmatrix` 两种成员都在，`stmatrix` ≥ 12（静态 16），`mma.sync.aligned.m16n8k8` ≥ 2，`m16n8k16` ≥ 10（静态 12），named `bar.sync` ≥ 7，`shfl.sync.idx` ≥ 16，非向量 `st.shared` = 0，`.local` = 0。数值以 f64 逆为参考、容差按一次 fp16 舍入相对 |T|max 定（探针用 2.5×10⁻³），不能要求 `max_diff == 0`；朝向/缺层/缺归约类错误 ≥ 0.1。

## 上游数字
- 落进主循环、替换「整块 64×64 f32 标量前代、每线程持 64 深的列」的首个正确版本：**−92.90%**；承重条件是该段每块串行、位于两个 consumer warpgroup 前面那个中间角色的关键路径上。
- 删掉出口段（下游直接吃 fp16 面并把逐列缩放并进自己的操作数）：−4.07%，两个改动不可分。
- 链深从 64 步降到 8 步 + 3 层；每层工作集 < 40 个寄存器。硬件型号条目未写，DSL 为 cutlass-dsl 4.6.1。

## 陷阱
- 不要用 `flat_divide` + `cute.select` + `iterator.align(16)` 切 swizzle 面的子块：`Pointer.align()` 生成的新指针**没有** swizzle 属性，静默数值错。`MemRange` 的 `Align` 要 ≥ swizzle 周期（`K_SW128` 为 1024 B）。
- 三类就地覆盖的汇合一个都不能省：每层开始前；h=32 写输出条之前（被覆盖的 A21 是本层所有 warp GEMM1 的 B，要等 4 个 warp 都读完）；x=0 写完到 x=1 读加写之间。
- fp16 解包不能照搬 bf16 的 `shl/and`，要用 `mov.b32 {lo, hi}, $1; cvt.f32.f16 $0, lo;`。
- `m16n8k8` 与 `m16n8k16` 的片段分组不同（acc→A 的 `ratio` 分别为 1 和 2），手写 `ratio` 换层就错；交给异步 proxy（wgmma 描述符 / TMA）前需 `fence_view_async_shared()` + 汇合。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tri_inverse_block_doubling.md`（Apache-2.0）。条目的认证状态：✅ Verified——`PROBE PASS max_diff=0.00126922`，R1/R2/C1 三条合同全过；落进主循环的两次改动各有探针 `PROBE PASS` 与 KEEP 评测（评测作业号未记录）；探针未随发布；API 符号按 cutlass-dsl 4.6.1；「把归约留在寄存器里再合并」不在认证范围内。
