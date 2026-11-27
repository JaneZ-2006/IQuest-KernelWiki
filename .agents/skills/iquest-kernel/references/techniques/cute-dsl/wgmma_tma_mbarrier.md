<!-- tags: gemm, attention; symptoms: sync-stall; sm90: sm_90a; evidence: static; bound: compute; role: starter; needs: none; h20: untested -->
# wgmma_tma_mbarrier：TMA load → mbarrier 流水 → WGMMA SS 主循环的最小可运行路径

**适用** 要用张量核吃满 SM90 算力的 GEMM / attention 主循环：gmem tile → 多级 smem 环形缓冲 → 张量核，consumer 要等「这一级的字节全部到齐」才能发 MMA。
**SM90** 需 sm_90a：`tma_load`（bulk async G2S）+ `mbarrier` + `wgmma` 在 Hopper 上是同一条数据通路。

## 症状
- 条目的说法：普通 `cp.async` + `mma.sync` 喂不饱 SM90 的张量核，需要 TMA（一条指令搬整块 tile，不经寄存器）+ WGMMA（直接读 smem）。
- 开发期：卡在 `make_tiled_tma_atom` / `tma_partition` 的参数形状、mbarrier 相位或 `cute.gemm` 上；挂死（consumer 永远等不到 full 相位）或静默错数。

## 做法
主机侧（TMA atom 只接受切掉 stage 维的单级 smem 布局）：

```python
TILE_M, TILE_N, TILE_K = 64, 64, 64   # the WGMMA atom's M-mode must = 64
AB_STAGE = 2
a_atom = warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(a_layout, cutlass.Float16, TILE_K),
    cutlass.Float16)
a_smem_layout_staged = cute.tile_to_shape(
    a_atom, (TILE_M, TILE_K, AB_STAGE), order=(0, 1, 2))   # k-major: order=(0,1,2)
smem_layout_1stage = cute.slice_(a_smem_layout_staged, (None, None, 0))
tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
    cpasync.CopyBulkTensorTileG2SOp(),        # bulk G2S without multicast
    a, smem_layout_1stage, (TILE_M, TILE_K),
    num_multicast=1,
)
```

`SharedStorage` 里每级两个 mbarrier（full + empty，各一个 Int64）：`cute.struct.MemRange[cutlass.Int64, AB_STAGE * 2]`；smem 缓冲按 1024 对齐。

kernel 侧：

```python
mainloop_pipeline = pipeline.PipelineTmaAsync.create(
    barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
    num_stages=AB_STAGE,
    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 4),
    tx_count=tma_copy_bytes,                   # bytes expected to arrive per stage
    cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),   # no cluster
)
tAsA, tAgA = cpasync.tma_partition(
    tma_atom_a, 0, cute.make_layout(1),        # no cluster: cta_crd=0, layout=1
    cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2))
cute.arch.sync_threads()   # the mbarrier init must be visible to the whole CTA before use

if warp_idx == 0:                              # producer
    producer_state = pipeline.make_pipeline_state(
        pipeline.PipelineUserType.Producer, AB_STAGE)
    for _ in range(K_TILES):
        mainloop_pipeline.producer_acquire(producer_state)   # wait for the stage to be empty
        cute.copy(tma_atom_a,
                  tAgA[(None, producer_state.count)],        # k-tile number count
                  tAsA[(None, producer_state.index)],        # stage number index
                  tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                      producer_state))
        mainloop_pipeline.producer_commit(producer_state)    # a NOP under TMA
        producer_state.advance()

consumer_state = pipeline.make_pipeline_state(
    pipeline.PipelineUserType.Consumer, AB_STAGE)
acc.fill(0.0)
tiled_mma.set(warpgroup.Field.ACCUMULATE, True)
warpgroup.fence()
num_k_blocks = cute.size(tCrA, mode=[2])          # TILE_K/atom_k (fp16: 4)
for _ in range(K_TILES):
    mainloop_pipeline.consumer_wait(consumer_state)          # wait for the full phase
    for kb in cutlass.range_constexpr(num_k_blocks):
        cute.gemm(tiled_mma, acc,
                  tCrA[(None, None, kb, consumer_state.index)],
                  tCrB[(None, None, kb, consumer_state.index)],
                  acc)
    warpgroup.commit_group()
    warpgroup.wait_group(0)          # release only after all WGMMAs of this stage have retired
    mainloop_pipeline.consumer_release(consumer_state)       # arrive empty
    consumer_state.advance()
```

（B 的 copy 与 A 相同，共用同一个 barrier 指针。）launch：`kernel(...).launch(grid=[...], block=[128,1,1], cluster=[1,1,1], stream=...)`。

## 判据
条目没有给 SASS 计数，只有数值判定（整数 fp16 输入对精确 fp32 参考）。其它条目用到的 SASS 助记符：TMA 为 `UTMALDG`，WGMMA 为 `HGMMA`，mbarrier 等待 / 到达为 `SYNCS.PHASECHK` / `SYNCS.ARRIVE`。

## 上游数字
没有计时认证。正确性：单 CTA、2 个 k-tile、2 级，**在 H100 上通过**，`PROBE PASS max_diff=0.0`。

## 陷阱
- `cute.copy` 必须带 `tma_bar_ptr=`，否则 consumer 永远看不到 full 相位（挂死）；`tx_count` = 该 barrier 一级期望的总字节数（A+B）：偏小提前放行（静默错数），偏大挂死。
- kernel 里必须用 `make_tiled_tma_atom` 返回的坐标张量（`tma_tensor_a`），不是原始 gmem 张量；`tma_partition` 之前 smem 和 gmem 两侧都要 `group_modes(t, 0, 2)`。
- pipeline state 的 `count`（单调的 k-tile 计数，索引 gmem）和 `index`（环形 stage 号，索引 smem）不能混用；`consumer_release` 必须在 `wait_group` 之后，否则 producer 覆盖 WGMMA 正在读的 smem。
- 这种不做 warp 分工的融合形式只有在 `AB_STAGE >= k-tile 数` 时才不死锁；真实主循环必须用 warp specialization（见 `warp_specialization`）。consumer 的 arrive 计数 = 实际调用 `consumer_release` 的 warp 数（单 warpgroup = 4）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_tma_mbarrier.md`（Apache-2.0）。条目的认证状态：GPU 探针认证，在 H100 上通过（`PROBE PASS max_diff=0.0`）；探针未随条目发布。条目未写 DSL 版本；其中的 `cute.make_fragment` 在较新版本里改名为 `cute.make_rmem_tensor`。
