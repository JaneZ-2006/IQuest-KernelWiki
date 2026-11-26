<!-- tags: attention, gemm; symptoms: sync-stall; sm90: yes; evidence: gain; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# persistent_tile_loop_ring_continuity：每 SM 一个常驻 CTA 按静态表走多个 tile，mbarrier ring 跨 tile 不复位，下一 tile 的操作数在本 tile 的供给环内提前发出

**适用** warp 专门化的 TMA/mbarrier kernel（1 个 copy-producer warp + 若干 consumer warpgroup），tile 数远大于 SM 数，原来「一个 CTA 做一个 tile 就退出」，每个 tile 都付一次 CTA prologue（描述符预取、mbarrier 初始化、第一个操作数的暴露 load、`setmaxnreg` 分档）。
**SM90** 可用：用 TMA（`cp.async.bulk`）、`mbarrier` 与具名 barrier；条目树的 consumer 是 WGMMA（`HGMMA`），那一段需 sm_90a。

## 症状
- launch trace：grid 远大于 SM 数（条目里 1024 对 132），每个 CTA 只做一个 tile。
- tile 权重随 tile 号线性变化（如因果掩码下 KV 长度随位置变）时，简单步长分配不均衡。
- 寄存器侧的跨 tile 复用见 `fixed_container_tile_loop`；本条只管 smem 与 mbarrier。

## 做法
1. **grid = SM 数**，每个 CTA 按静态蛇形表走 tile（偶数轮正向、奇数轮反向，使相邻两轮权重和与 CTA 号无关）。调度簿记只用 `bidx` 和编译期常量、用除法不用分支，整条链留在 uniform 寄存器里：

```python
def _tile_work(i, cta):               # round i -> tile number t (snake: even rounds forward, odd rounds reversed)
    off = cta + (i & 1) * ((GRID - 1) - 2 * cta)
    t = i * GRID + off
    return t, n_stages_of(t)
```

2. **ring 不在 tile 边界复位**：stage 下标和 phase 由双方各自维护、从不清零的累计计数 `run` 推出。producer 的 phase 多 +1，consumer 不加：

```python
run = cutlass.Int32(0)                 # stage running count over the CTA's lifetime, never cleared
for i in cutlass.range(n_rounds):
    t, n_st = _tile_work(i, cta)
    for j in cutlass.range(n_st):
        m = run + j
        idx = m % STAGE
        ph = (m // STAGE + 1) % 2      # consumer 侧是 ph = (m // STAGE) % 2
        cute.arch.mbarrier_wait(mbar[(None, MB_Y_EMPTY + idx)].iterator, ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar[(None, MB_Y_FULL + idx)].iterator, Y_BYTES)
        cute.copy(tma_y, tYgY[(None, coord_of(t, j))], tYsY[(None, idx)],
                  tma_bar_ptr=mbar[(None, MB_Y_FULL + idx)].iterator)
        if i + 1 < n_rounds:
            if j == R - 1:             # first R stages of this tile issued -> issue the next tile's X
                _x_issue(i + 1)
    if i + 1 < n_rounds:
        if n_st < R:                   # short-tail tile: the same issue goes after the loop
            _x_issue(i + 1)
    run = run + n_st                   # advanced at the top level of the loop body
```

3. **每 tile 重装的操作数 X 放进带 X-full / X-empty 握手的槽**（槽是 staged 布局最慢的最后一个 mode）；槽数为 2 时，本 tile 的供给环发完第 R 个 stage 就发下一 tile 的 X：

```python
def _x_issue(rnd):                     # round rnd's X goes into slot rnd % X_SLOTS
    slot = rnd % X_SLOTS
    ph = (rnd // X_SLOTS + 1) % 2      # the producer leads by one phase
    cute.arch.mbarrier_wait(mbar[(None, MB_X_EMPTY + slot)].iterator, ph)
    with cute.arch.elect_one():        # expect-tx is a single-thread instruction
        cute.arch.mbarrier_arrive_and_expect_tx(mbar[(None, MB_X_FULL + slot)].iterator, X_BYTES)
    cute.copy(tma_x, tXgX[(None, coord_of(rnd))], tXsX[(None, slot)],      # the copy is issued by the whole warp
              tma_bar_ptr=mbar[(None, MB_X_FULL + slot)].iterator)
```

4. consumer 每 tile 只复位累加器和统计量；尾部把输出写回本 tile 自己槽的别名区，store 被读走（`cp_async_bulk_wait_group(0, read=True)`）之后才 arrive X-empty。

条目没有给 CUDA C++ 写法；对应 PTX 是 `mbarrier`（phase-parity、expect-tx）与 `cp.async.bulk.wait_group.read`。

## 判据
- launch trace 的 grid 变为 SM 数；动态 smem 增量 = 第二个槽的字节数（条目 164864 → 197632 B）。
- cubin 不变量：`LDL+STL == 0`（槽切片是地址运算），`HGMMA` 条数不变。
- 正确性契约：把 CTA 数钉小（每 CTA 多个 tile、ring 多次回绕），覆盖最后一个短轮的**两种奇偶**；目的缓冲先填 NaN；同一输入 launch 12 次，全部在容差内且逐位相同。
- 读 traced 布局的 `cute.cosize` × 元素字节数：X 缓冲必须正好是 槽数 × 单 tile 字节。

## 上游数字
一次运行的读数（1 个 copy-producer warp + 2 个 consumer WG，2-stage Y ring，每 CTA 7–8 个 tile，132 个 SM），不是通用百分比：
- 单槽常驻：gate 0.2421 → 0.2402 ms（−0.78%），几乎不值钱。
- 第二个槽 + 下一 tile 的 X 提前发出：0.2424 → 0.2284 ms（−5.78%），tensor 69.27 → 72.22%。两步是一个整体包。
- 每个 WG 独立收尾（去掉两道 256 宽会合）：0.2262 → 0.2198 ms（−2.83%），同时 `smem_wavefronts_st` +45%。

## 陷阱
1. 一侧复位另一侧不复位、槽 phase 不交替、ping-pong 的一次性预 arrive 每 tile 重复 = 挂死，而且第一个 tile 看不出来；一 CTA 一 tile 的形状测不出本条任何错误。
2. 三种静默错误：调度表不是双射（漏 / 重 tile）；每 tile 状态没复位；store 还没读完别名区就释放 X-empty。结果都是有限、看着合理、且是竞争。「两个槽」与「一个槽被索引两次」运行期不可区分。
3. X-empty 的 arrive 计数是 1（发 store 并等它读完的那一个线程，每 WG 各有 store warp 时 = store warp 数），不是 consumer warp 数；照抄 Y-empty 的计数就死锁。
4. expect-tx 放在 `elect_one` 里，TMA copy 由整个 warp 发；发 store 的谓词必须按 warp 对齐（`warp_idx == k`，不是 `tidx == k`）。producer 退出 epilogue 会合后会合宽度必须跟着改，否则挂死。

来源：ForgeKernel `hw_kb/cutedsl/sm90/persistent_tile_loop_ring_continuity.md`（Apache-2.0）。条目的认证状态：两步各有 GPU 认证探针（单槽六项契约、双槽七项契约全过，`PROBE PASS max_diff=0.00311646`）+ KEEP 评测；每 WG 独立收尾只由整核正确性检查承载、没有单独探针；探针未随发布，条目未注明 DSL 版本。
