<!-- tags: gather-select, attention; symptoms: load-sink, spill, branch-loop, smem-conflict; sm90: yes; evidence: gain; bound: memory, compute; role: technique; needs: none; h20: untested -->
# gather_index_prefetch_predicated：带无效行的 gather 拆成两段——下标段「钳位 select + 无条件 load + live 标志」，拷贝段「按 live 连发 cp.async / 整行 STS.128 清零」

**适用** `smem[r] = src[idx[r]]`，`idx` 运行期从 gmem 读；每线程负责多行，每行若干条 16 B `cp.async`，行集里混有无效行（哨兵下标 / 超出运行期有效长度），无效行在 smem 里必须是 0。
**SM90** 可用：`ld.global`、`cp.async`、`st.shared` 的 `.v4.b32` 形式都是 sm_90 指令。

## 症状
- 源码形状（主判据）：每行一个 `if slot < n_valid: idx = mIdx[slot]`（load 在 `if` 区域内），同一迭代里紧跟 `if live: copy×k`。
- SASS：`LDG.E`（32-bit 下标 load）与 `LDGSTS` 逐行交错 `LDG · LDGSTS×8 · LDG×3 · …`；数「第一条 `LDGSTS` 之后还出现的 `LDG`」（`ldg_after`），≥1 必是串行形式，目标 = 0。
- spill 指纹：`cuobjdump -res-usage` 报 `REG:255` 且 `STACK` 非零，`LDG` 与第一条 `LDGSTS` 之间有几十条 `STL`/`LDL`。
- 清零写成逐元素标量：每 lane 每行 64 条 `STS.U16`，ptxas 不会替你合并成向量 store。

## 做法
1. load 必须落在无分支的直线代码里；谓词进 live 标志，不进 load。
2. 越界用 **select** 钳位：「只含一条纯寄存器赋值的 `if`」会被 if-convert 成 `SEL`；嵌套 `if idx >= 0: if idx < n_src:` 换成布尔 `&`。
3. 拷贝段分支时谓词已在寄存器里，4 行之间没有 load。
4. 清零用向量写法，两种都认证为 `STS.128`：`cute.flat_divide(...)` + `.fill(0.0)`，或 128-bit `CopyUniversalOp` 的 `TiledCopy` 从循环外建一次的零片段拷入。

```python
for n in cutlass.range(n_blk):                       # runtime block count
    nb = n_blk - 1 - n
    # ---- phase 1: 4 indices + 4 lives, straight-line code, no branches ----
    idxs, lives = [], []
    for rr in cutlass.range_constexpr(4):
        r    = grp + rr * 16
        slot = nb * 64 + r
        slot_c = cutlass.Int32(0)                    # the clamp is a select, not a branch
        if slot < CAP:
            slot_c = slot
        idx  = cutlass.Int32(mIdx[(bidx, slot_c)])   # unconditional load
        live = (slot < tl) & (idx >= 0) & (idx < n_src)   # row-level predicate, same value across the 8 lanes
        idxs.append(idx)
        lives.append(live)
    # ---- phase 2: 8 back-to-back cp.async if live, otherwise 8 STS.128 zero fills ----
    for rr in cutlass.range_constexpr(4):
        r = grp + rr * 16
        if lives[rr]:
            for t in cutlass.range_constexpr(8):
                thr_c = tiled_g2s.get_slice(t * 8 + glane)
                cute.copy(tiled_g2s, thr_c.partition_S(mSrc[(idxs[rr], None)]),
                                     thr_c.partition_D(sKV[(r, None)]))
        else:
            chunks = cute.flat_divide(sKV[(r, None)], (8,))   # 64 16 B chunks
            for t in cutlass.range_constexpr(8):
                chunks[(None, t * 8 + glane)].fill(0.0)        # one STS.128
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.fence_view_async_shared()
    cute.arch.sync_threads()                          # or a 128-wide named barrier
```

条目没有给 CUDA C++ 原文；对应 PTX 是 `ld.global`、`cp.async`、`st.shared` 的 `.v4.b32`。交接（commit / wait_group(0) / fence / barrier）不变，清零是普通 STS，被同一个 fence + barrier 覆盖。

## 判据
| 读数 | 目标形式 | 反模式 |
|---|---|---|
| 第一条 `LDGSTS` 之后的 `LDG` 数 | **0** | 3 |
| 行程指纹 | `LDGx5 LDSx3 LDGSTSx8 STS.128x8 …`，行间无 `BRA` | `LDG STLx93 LDLx8 LDG LDSx3 LDGSTSx8 LDGx3 BRA …` |
| `STS.128` / `STS.U16` | 32 / 0 | `STS.U16 = 256` |
| `-res-usage` | `REG 208 · STACK 0`，`LDL = STL = 0` | `REG 255 · STACK 376`，`LDL = STL = 93` |

统计时 `LDGDEPBAR`（commit）以 `LDG` 开头，要先于 `LDG` 归类。`ldg_after = 0` 不代表健康，判据必须包含指令数和计时。

## 上游数字
- 认证探针（同一 kernel 五种构建，1 CTA/SM）：两段 + 向量清零 75.17 / 75.62 µs（`instr 472`）；逐行 `if` + 向量清零 80.94 µs（`ldg_after 0`、`instr 496`，慢 7.7%）；两段 + 标量清零 117.77 µs（1.567×）；逐行 + 标量 118.02 µs。
- 生产 kernel（gather-attention 树，同作业单变量）：只改下标段、清零仍是标量，+13.84%；完全去掉下标依赖的上界 +13.25%；清零改向量的时间变化 +1.05%（噪声内）。两项一起落地 72.06 → 63.21 ms。
- 条目未写明这些数字的 GPU 型号。

## 陷阱
1. `STACK ≠ 0` 且 `STL` 落在 `LDG` 与第一条 `LDGSTS` 之间时，先修清零再看 LDG 顺序：swizzle 视图每个元素地址是循环不变量，被整体外提（93 个）导致 spill，ptxas 为腾寄存器把聚好的 `LDG` 又沉下去。`STACK = 0` 时两段拆分与清零是两笔独立的账。
2. 钳位区域里只能有一条纯寄存器赋值；含内存访问（`slot_c = mIdx[...]`）就又是分支。动态 `if` 内赋值的变量要先在外面声明；list 的 append 只能在 `range_constexpr` 顶层。
3. live 必须是行级量：同一行的 8 个 lane 算出同一个值，不能混入 lane 分量，否则一行半拷贝半清零。
4. 减预算（`setmaxnreg.dec` 之后）的 producer 里不要用这种逐个取地址的 `cute.copy` 形式（spill 悬崖）；「本条目的成批两段下标 + src-size 清零的拷贝段」组合**未经探针认证**。

来源：ForgeKernel `hw_kb/cutedsl/sm90/gather_index_prefetch_predicated.md`（Apache-2.0）。条目的认证状态：✅ Verified，`PROBE PASS max_diff=0.0`（本次认证第 2 轮，八项契约全过）；探针未随发布，条目未注明 DSL 版本。
