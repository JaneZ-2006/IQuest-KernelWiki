<!-- tags: attention, gemm; symptoms: sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# per_slot_landing_depth：同一个 smem 落地区里，只给「full 等待后立刻被读」的操作数流加一级 stage 深度，其余保持 1 级

**适用** 融合主 kernel 的单层 TMA 落地区，多条操作数流共用一个已贴近上限的 smem 预算，各流「`full` 等待点 → 第一个消费它的 GEMM」的距离不同。
**SM90** 可用：基于 TMA + `PipelineTmaAsync`（mbarrier）流水；条目的落地树里深槽还喂 WGMMA 描述符，那一段需 sm_90a。

## 症状
- smem 动态用量离上限只剩几百字节，不允许「每条流都加深一级」；而有的流在趟顶 `full` 等待后立刻被第一个 GEMM 读，有的流要等好几段之后才有第一个读者。
- 前提（否则不适用）：consumer 的 atom 粒度 = 供给 stage 粒度（一个 stage 正好是 consumer 的一口）；各流距离都一样（全在趟顶被读）时没有深浅可分。
- 条目的 NCU 信号（我们拿不到）：`tensor_pct` 中低、`stall_barrier` 健康。

## 做法
1. 按「`full` 等待点 → 第一个消费 GEMM」的距离给流排序：立刻被读的是**深槽**（2 stage，producer 领先一拍）；下游才被读的是**浅槽**（1 stage，其到达延迟已被前面的段盖住）。
2. 深槽单独建带 stage 维的布局，stage mode 在最外层；浅槽的 `full` 等待从趟顶下移到本趟第一个真正读它的段之前。
3. producer 两套状态：浅槽喂**本块**，深槽喂**下一块**；谓词只包 copy，acquire / commit / advance 无条件。进循环前先发一次第一块的深槽（预热拍）。
4. consumer 两套状态：趟顶先等深槽、跑只依赖深槽的段，再等浅槽。

条目标明以下是**伪代码**（变量名来自某棵具体的树，API 名是真实的 CuTe DSL 名，形状和 order 换一棵树要重定）：

```python
# (a) separate layout for deep slots: stage mode OUTERMOST (one whole block per stage, sliceable across stages)
l_k2 = cute.tile_to_shape(atom_128b, (C, DH, NST), order=(0, 1, 2))
# (b) MN-major transposer of the deep slots: the stride of the stage dim = **the element count of that slot's whole tile**
t_k2 = cute.composition(l_k2, cute.make_layout((DH, C, NST), stride=(C, 1, C * DH)))

for it in cutlass.range(n_iter):
    c = chunk_of(it)
    # ps1 (depth 1): shallow slot, feeds **this block** c
    pipe_shallow.producer_acquire(st_ps1)
    copy(tma_atom, g_shallow[c], s_shallow[(None, st_ps1.index)])
    pipe_shallow.producer_commit(st_ps1)
    st_ps1.advance()
    # ps2 (depth 2): deep slot, feeds **the next block** (one beat ahead)
    pipe_deep.producer_acquire(st_ps2)                 # unconditional
    if it + 1 < n_iter:                                # issue the copy only if there is a next block
        copy(tma_atom, g_deep[next_chunk_of(it)], s_deep[(None, st_ps2.index)])
    pipe_deep.producer_commit(st_ps2)                  # unconditional
    st_ps2.advance()                                   # unconditional

for it in cutlass.range(n_iter):                       # consumer
    stg = st_c2.index                                # runtime stage index of the deep slot
    pipe_deep.consumer_wait(st_c2)
    oK = cute.local_tile(sK, (C, DH), (0, 0, stg))   # ← stage coordinate **last**
    seg_a_only_deep(oK)                              # segment depending only on the deep slot
    pipe_shallow.consumer_wait(st_c1)                # ← the shallow slot waits only here
    seg_b_shallow()
```

条目没有给 CUDA C++ 写法。

## 判据
- smem 账：动态 smem 的增量正好等于「每个深槽多一整块」的字节数（条目里 24576 B = `C×DH×2` 16 KiB + `C×C×2` 8 KiB），且仍在上限内。
- 正确性必须上 GPU 探针：深浅不匹配的错误全部表现为静默读旧数据或挂死，CPU 推理判不出。
- 条目明确说 dossier 的 `rings` 读数**不能**作为证据。

## 上游数字
一次 KEEP，stage 数从 (1,1,1,1,1,1) 改成 (1,1,2,1,1,2)：gate 0.9676 → 0.8482 ms（−12.3%），`tensor_pct` 22.19 → 26.79，`smem_dynamic` 206848 → 231424 B（距 232448 B 上限 1024 B）；独立探针 `PROBE PASS max_diff=0.0037`（5/5 契约）。
这不是通用的 −12.3%：是同一棵树上「深槽提前供给 + consumer 趟顶先读深槽 + 浅槽等待下移」三者之和，条件是融合单层落地区、6 条流、粒度相等、smem 贴上限；该轮寄存器侧 spill 非零，深浅切换对寄存器账的贡献未隔离（`[UNVERIFIED-BOUNDARY]`）。条目未写明 GPU 型号。

## 陷阱
1. 「所有槽都 +1」不是一回事：浅槽加深只占 smem、一个等待也不减少（条目里该结构上被判为负收益）。
2. 深槽转置视图的 stage 步长 = **该槽整个 tile 的元素数**（`C×DH` 的取 `C*DH`，`C×C` 的取 `C*C`），各槽自己算；取错则 stage 切片读到相邻块的字节——有限、看着合理、但是错的。
3. 深槽的操作数视图要用运行期 stage 切片且 stage 坐标放最后；固定的 rank-2 视图 = 永远读 stage 0，深度 > 1 时静默出错。
4. 把 advance 也包进「有下一块」的谓词会让状态停滞、下一轮 stage 下标漂移（死锁）；漏掉预热拍则第一趟趟顶的 `consumer_wait` 等在空槽上。

来源：ForgeKernel `hw_kb/cutedsl/sm90/per_slot_landing_depth.md`（Apache-2.0）。条目的认证状态：GPU 认证（一次 KEEP 的 smem 账 + 独立 max_diff 探针 `PROBE PASS` 5/5 + 整机读数）；示例为伪代码，寄存器侧贡献标为 `[UNVERIFIED-BOUNDARY]`；探针未随发布，条目未注明 DSL 版本。
