<!-- tags: gemm, attention, launch; symptoms: none; sm90: sm_90a; evidence: static; bound: overhead; role: technique; needs: tensor-core, async-pipeline, cluster; h20: untested -->
# tma_multicast_cluster：cluster launch + TMA multicast——簇内每个 CTA 只取 1/N，由 TMA 单元广播到全簇的 smem，同一份数据的 gmem 读量降到 1/N

**适用** 相邻 CTA 要读同一份操作数的 GEMM / conv / 注意力（A 侧沿 N 广播、B 侧沿 M 广播）；内存带宽是瓶颈、producer 喂不饱 consumer 时。
**SM90** 需 sm_90a：条目明言 cluster 指令（`block_idx_in_cluster`、`cluster_arrive_relaxed`、multicast TMA）在不带 `a` 的 `sm_90` 下被 ptxas 拒绝，需 `CUTE_DSL_ARCH=sm_90a`。

## 症状
- launch 写着 `cluster=[1,1,1]` 且所有 atom 都是 `num_multicast=1`；或只改了其中一处。
- `cluster=[2,1,1]` + `num_multicast=1`：能跑、结果对，但每个 CTA 各取一份，**一个字节带宽都没省**——静态看不出，只能从 gmem 读字节量看出。

## 做法
四处必须一起改（条目，cluster `[2,1,1]`、A 侧广播）：

```python
# 1) multicast 有自己的 op 类；普通 op 传 num_multicast != 1 会在主机侧 ValueError
tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
    cpasync.CopyBulkTensorTileG2SMulticastOp(),   # not CopyBulkTensorTileG2SOp
    a, smem_one, (TILE_M, TILE_K),
    num_multicast=NUM_MULTICAST,  # must equal the cluster extent in that direction
)

# 2) V 维在 sm90 恒为 1，cluster 的轴放进 M/N
cta_layout_mnk  = cute.make_layout((CLUSTER_M, CLUSTER_N, 1))
cta_layout_vmnk = cute.make_layout((1, *cta_layout_mnk.shape))
mcast_size = num_mcast_ctas_a + num_mcast_ctas_b - 1
mainloop_pipeline = pipeline.PipelineTmaAsync.create(
    barrier_storage=storage.mbar.data_ptr(),
    num_stages=AB_STAGE,
    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
    consumer_group=pipeline.CooperativeGroup(
        pipeline.Agent.Thread, num_consumer_warps * mcast_size),
    tx_count=tma_copy_bytes,
    cta_layout_vmnk=cta_layout_vmnk,
)

# 3) mask 与 box 切分
cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
cta_coord_vmnk = cta_layout_vmnk.get_hier_coord(cta_rank)
a_mcast_mask = cpasync.create_tma_multicast_mask(
    cta_layout_vmnk, cta_coord_vmnk, mcast_mode=2)
a_cta_layout = cute.make_layout(
    cute.slice_(cta_layout_vmnk, (0, 0, None, 0)).shape)
tAsA, tAgA = cpasync.tma_partition(
    tma_atom_a, cta_coord_vmnk[2], a_cta_layout,
    cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2))
cute.copy(tma_atom_a, tAgA[(None, pstate.count)], tAsA[(None, pstate.index)],
          tma_bar_ptr=mainloop_pipeline.producer_get_barrier(pstate),
          mcast_mask=a_mcast_mask)

# 4) launch
kernel(...).launch(grid=[grid_m, grid_n, 1], block=[NUM_THREADS, 1, 1],
                   cluster=[CLUSTER_M, CLUSTER_N, 1], stream=stream)
```

consumer 侧与无 cluster 版本逐字相同。条目未给出对应的 PTX 指令拼写或 CUTLASS C++ 封装名（只引用了官方 hopper `dense_gemm.py`）。

## 判据
- 静态：launch 的 `cluster` 大小 == `size(cta_layout_vmnk)`；`grid` 每一维是对应 cluster 维的整数倍；A/B 两侧 op 类与 `num_multicast` 各自匹配。
- 动态：不挂死、数值正确，且 gmem 读字节量相对无广播版下降。条目没有给 SASS 判据。

## 上游数字
没有计时认证，也没有 GPU 认证（条目的 GPU certification 一栏为空，「待 GPU 探针通过后填写」）。

## 陷阱
- **`tx_count` 不乘 N，consumer 的 arrive 计数要乘 `mcast_size`**，方向相反：前者乘了永远填不满 → 挂死；后者不乘则 empty barrier 提前翻转，producer 覆盖还在读的 stage → 静默数据竞争。
- `tma_partition` 的 `cta_coord`/`cta_layout` 是 box 的切分器；沿用单播的 `(0, cute.make_layout(1))` 会让 N 个 CTA 发同一片，barrier 只收到 1/N 字节，第一次 `consumer_wait` 永远挂住。
- `PipelineTmaAsync.create()` 在 `size(cta_layout_vmnk) > 1` 时内部已做 `mbarrier_init_fence()` + `cluster_arrive_relaxed()` + `cluster_wait()`，必须所有线程都执行到（放在 producer/consumer 分支之前），不要再手写一遍。
- mask 用 `create_tma_multicast_mask` 算（返回 `Int16`），不要手写 `(1 << CLUSTER) - 1`；multicast 要求目标 smem 偏移在簇内每个 CTA 都相同。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tma_multicast_cluster.md`（Apache-2.0）。条目的认证状态：未经 GPU 认证（⬜ 待填）；内容来自 CuTe DSL / CUTLASS 官方源码阅读，条目称 4.4.2 的 python 包与 4.6.1 的示例一致。
