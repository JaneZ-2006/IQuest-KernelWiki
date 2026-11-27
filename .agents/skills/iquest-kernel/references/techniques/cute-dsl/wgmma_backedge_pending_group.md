<!-- tags: gemm, attention; symptoms: sync-stall, spill; sm90: sm_90a; evidence: mixed; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# wgmma_backedge_pending_group：在飞的 wgmma 组跨过动态循环回边时 ptxas 把整个函数的 HGMMA 串行化——指纹、验收与安全写法

**适用** 带动态主循环的 WGMMA kernel，在改任何 `wait_group` 的深度或位置（想让循环顶部的 barrier 等待被在飞的 MMA 盖住）之后。
**SM90** 需 sm_90a：现象是 ptxas 对 `wgmma.mma_async` 的整函数流水分析，条目的读数全部来自 SM90 的 cubin。

## 症状
- 正确性仍然通过，但设备时间恶化两位数百分比；没有任何编译期警告（DSL 路径不透出 ptxas 的 advisory）。
- SASS：每条 `HGMMA` 后面紧跟一条 `WARPGROUP.DEPBAR.LE gsb0, 0x0`，**所有**链都这样（包括没改过的链），`LE 0x1` / `LE 0x2` 全部消失。
- 机制：一段「`wgmma.fence` / 第一条 wgmma → 收割它的 `wait_group`」内，只要有一条非 wgmma 指令读写了累加器寄存器（或 A 寄存器操作数），ptxas 就放弃**该函数全部** wgmma 的异步流水。碰累加器的指令可能是编译器自己放的（phi 拷贝、下沉到 `wgmma.fence` 之后的清零 `mov 0`）。

## 做法
(a) 安全写法：回边之前排空，循环头永远没有在飞的组。

```python
for it in cutlass.range(n_trip):
    consume(acc)                                  # first reader at the top of the trip
    if it + 1 < n_trip:                           # last-trip exit: no more issues
        stg = (it + 1) % NSTAGE
        acc.fill(0.0); warpgroup.fence()
        issue_slab(acc, stg, lo=True);  warpgroup.commit_group()
        warpgroup.wait_group(1)                   # the previous group retires
        issue_slab(acc, stg, lo=False); warpgroup.commit_group()
        warpgroup.wait_group(0)                   # <- drain before the back edge
    else:
        warpgroup.wait_group(0)
```

(d) 想多盖一段工作又不跨回边：把独立工作挪进**同一循环体**，放在 `commit_group()` 和体尾 `wait_group(0)` 之间，排空点不动。

```python
    warpgroup.fence()
    issue_rs_chain(acc, a_regs, b_smem=stage)     # A resident in registers, B reads the smem slot
    warpgroup.commit_group()
    publish_next_ids(slot=other)                  # <- independent work: gmem index load + predicate arithmetic + STS
    warpgroup.wait_group(0)                       # <- the drain point stays at the end of the body
```

被盖住的工作必须：不读写在飞链的累加器；不改写 RS 链的 A 寄存器；写的 smem 不是在飞链的操作数。
永远错的写法（阳性对照）：`commit_group()` 之后、`wait_group(0)` 之前读一次 `acc[0]`。

## 判据
每次改等待深度或排空点位置后，对**要交付的 kernel 自己的 cubin** 做整函数统计：

```bash
cuobjdump -sass <kernel>.cubin | grep -cE '\bHGMMA'                      # H
cuobjdump -sass <kernel>.cubin | grep -cE 'WARPGROUP\.DEPBAR'            # D
cuobjdump -sass <kernel>.cubin | grep -oE 'WARPGROUP\.DEPBAR\.LE [^,]+, 0x[0-9a-f]+' | sort | uniq -c
```

- `D / H ≤ 0.25`，且没有「≥ 8 条连续 HGMMA 各自紧跟 `DEPBAR.LE … 0x0`」；病态是 `D / H ≈ 1.0`。
- 正向判据：本该保留的非零深度（`LE 0x1`、`LE 0x2`）逐条仍在直方图里。
- 分诊：串行化读数 + spill 为 0 → 流水段内被触碰，退回 (a)；串行化 + `LDL`/`STL` 非零 → A fragment / 累加器丢了寄存器位置，**不要动等待深度**。

## 上游数字
- 探针（GPU 认证）：`drain` D/H 0.156，`carry`（回边携带）0.156，`early_read` ≥ 0.9 且 `ms(early_read) / ms(drain) ≥ 1.15`——孤立 kernel 里回边携带本身不触发。
- 真实主循环（KEEP 评测读数，同一 kernel 改一行前后）：回边携带 2.2493 → 2.9735 ms（+32%）；排空点挪到下一趟顶部（深度仍为 0）67.1738 → 93.4879 ms（+39%）；tile 回边携带 0.214 → 0.31928 ms，HGMMA 后紧跟 `LE 0x0` 的 3 → 40 / 40。
- 写对的收益很小：形式 (d) 只值 67.1738 → 66.9123 ms（−0.4%）。硬件型号条目未写。

## 陷阱
- 「孤立探针里干净」不等于「主循环里干净」；只统计内层循环体也看不出来，串行化是整函数的。
- `wait_group` 立即数不变也能跨回边：是否携带只取决于回边处有没有在飞的组。
- 让每个 `wait_group(N)` 处的在飞组数成为编译期事实：边界 tile 宁可多发一条没人读的死链再统一排空，不要用运行时谓词在两种等待深度间选（因果未单独隔离，条目标 `[INFERRED]`）。
- 通过验收的携带仍可能输：如果这个等待点同时归还一个 stage，推迟归还的代价更大（2.2617 → 2.4774 ms）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_backedge_pending_group.md`（Apache-2.0）。条目的认证状态：探针 GPU 认证（`PROBE PASS max_diff=0.0`，三项契约通过）；主循环读数为 KEEP 认证；触发归因（运行时谓词、具体触碰指令）标为 `[INFERRED]` / `[to be checked]`。条目未写 DSL 版本。
