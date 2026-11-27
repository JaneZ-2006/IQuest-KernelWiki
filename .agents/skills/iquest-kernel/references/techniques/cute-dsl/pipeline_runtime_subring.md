<!-- tags: gemm, attention, fp8-quant; symptoms: sync-stall; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# pipeline_runtime_subring：把「所有 consumer 挂在同一个 arrive 计数上」的 TMA 流水拆成每个 warpgroup 一条独立子环，用运行期下标切 barrier 子区间

**适用** 一个 producer warp 给 N 个计算 warpgroup 供数，原先所有 WG 等同一个 stage 的同一对 barrier（快的等慢的），想让第 i 个 WG 在第 k 轮读 stage `(k + phase_i) % STAGE`，错开相位。
**SM90** 可用：基于 TMA + `mbarrier` 的 `PipelineTmaAsync`；条目来自 sm90 树上一个 fp8 打分类算子。

## 症状
- 结构上：多个计算 WG 在同一相位一起空等——每个 WG 等同一 stage 的同一对 full/empty barrier，empty barrier 的 arrive 计数是全部 consumer warp 数。
- 构建上：`wg_idx` 是运行期值，Python list 里的 N 个 pipeline 对象不能用它索引（list 索引发生在 trace 期）。

## 做法
不是「选」一个对象，而是让每个 WG 用运行期切出的 barrier 子区间**自己建**流水。N 条子环共用一个 barrier `MemRange`，看成 `(2*STAGE, N_RINGS)`，第 i 条环占第 i 列：

```python
def _make_pipe(bar_t, ring_idx, tx_count):
    return pipeline.PipelineTmaAsync.create(
        barrier_storage=bar_t[(None, ring_idx)].iterator,
        num_stages=STAGE,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        # arrive count = the real number of consumer warps of this sub-ring (here 1 WG = 4 warps),
        # not the number of all consumer warps
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
        tx_count=tx_count,
        cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
    )

bar_t = storage.bars.get_tensor(              # MemRange[Int64, STAGE*2*N_RINGS]
    cute.make_layout((STAGE * 2, N_RINGS), stride=(1, STAGE * 2)))

if wg_idx == N_RINGS:                          # producer warpgroup
    if warp_idx == PRODUCER_WARP:
        for ring in cutlass.range_constexpr(N_RINGS):
            pipe = _make_pipe(bar_t, ring, tx_bytes)
            phase = (ring * DELTA) % STAGE
            st = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, STAGE)
            for ti in cutlass.range(n_tile):
                slot = (st.index + phase) % STAGE      # phase relabelling
                sub = ring * STAGE + slot              # slot in the merged staged layout
                pipe.producer_acquire(st)
                bar = pipe.producer_get_barrier(st)
                cute.copy(tma_atom, gsrc[(None, ti * N_RINGS + ring)],
                          ssub[(None, sub)], tma_bar_ptr=bar)
                pipe.producer_commit(st)
                st.advance()
else:                                          # every math WG runs the same traced body
    pipe = _make_pipe(bar_t, wg_idx, tx_bytes)  # wg_idx is a runtime value -- this is the recipe
    phase = (wg_idx * DELTA) % STAGE
    st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGE)
    for ti in cutlass.range(n_tile):
        pipe.consumer_wait(st)
        sub = wg_idx * STAGE + (st.index + phase) % STAGE   # same relabelling as the producer
        ...  # consume stage `sub`
        pipe.consumer_release(st)
        st.advance()
```

条目没有给 CUDA C++ 写法；手写时对应的是每个 WG 一组独立的 mbarrier full/empty 对，empty 的 init 计数 = 该 WG 的 warp 数。

## 判据
- 条目没有给 SASS 计数判据；验收靠 GPU 探针：运行期切片的 barrier 被接受、各条流独立推进、staging 往返与两侧相位重标一致。
- 认证几何必须绕环不止一圈：`n_tile` 严格大于 STAGE 且不等于正好一圈（`n_tile == STAGE` 是对相位重标**最弱**的测试，错的重标测不出来）。

## 上游数字
没有计时认证。条目只说同一构造在成品 kernel 里通过了整核门槛（正确性 + 性能都过），未给数字。

## 陷阱
1. arrive 计数必须等于该子环真实的 consumer warp 数（示例 4）；保留拆分前的总数（如 16）不是数值错误而是**死锁**——empty barrier 永远填不满。
2. producer 与 consumer 必须各自独立算出同一个相位重标 `(state.index + phase_i) % STAGE`；不一致的结果是死锁或读到旧数据，全部表现为静默或挂死，CPU 推理判不出。
3. `tx_count` 是该子环一个槽里**所有** TMA 字节（同槽搬的每个张量都算，如数据块加它的 scale 条）；漏一个 → `producer_commit` 永不完成。
4. 在 staged `if`/`for` 里调用的 helper 不能用闭包捕获运行期值（`SCOPE_CLOSURE_CAPTURE`），barrier 张量和下标都要显式传参；barrier `MemRange` 一次分配 `STAGE * 2 * N_RINGS` 个 Int64，按列主序切环。

来源：ForgeKernel `hw_kb/cutedsl/sm90/pipeline_runtime_subring.md`（Apache-2.0）。条目的认证状态：GPU 认证探针三项契约全部 `PROBE PASS`（探针未随发布，来自一个 fp8 打分类算子），同一构造在成品 kernel 里通过整核 M0 门槛；条目未注明 DSL 版本。
