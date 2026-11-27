<!-- tags: gemm, attention, gather-select; symptoms: none; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# tma_flat_restage_box_rank：TMA 的 box 每维最多 256 个元素，更长的连续段拆成两维 `(256, run/256)`，地址函数不变、描述符多一维

**适用** 用 tensor map TMA（`cp.async.bulk.tensor`）把一段长于 256 个元素的**连续**数据一次搬进 smem；典型是把数据先按目标地址函数在全局内存里重排成一块平铺暂存区，之后每个 stage 只是「搬一段连续字节」。
**SM90** 可用：这是 `cuTensorMapEncodeTiled` 的 box 上限与 `.3d` load；`.3d` 这种 load 字符串在本地用 CUDA 12.8 `-arch=sm_90a` 仅编译复核通过（SASS `UTMALDG.3D`）。编码器读数来自 sm_100 机器上的探针。

## 症状
写了平铺描述符、某个 box 维 > 256，`cuTensorMapEncodeTiled` 直接返回错误。或者以为建的是 2D 描述符，SASS 里却是 `.3D`（反之亦然）。

## 做法
dim0 = 256 个连续元素，dim1 的步长 = 256 × 元素字节，box `{256, run/256}`：地址函数 `256·j + i` 与「一维、步长 1」按字节相同；平铺区再按块索引时就是 rank 3。
```cpp
// flat staging area: C1 blocks x C0 segments x RUN 16-bit elements, segment (c0, c1) starts at (c1*C0 + c0) * RUN. RUN = 2048.
constexpr int RUN = 2048, C0 = 4, C1 = 3;
static_assert(RUN % 256 == 0, "split factor must divide the run");
cuuint64_t dims[3]    = {256, (cuuint64_t)C0 * (RUN / 256), C1};
cuuint64_t strides[2] = {256 * 2, (cuuint64_t)RUN * C0 * 2};   // every non-innermost stride is a multiple of 16 B
cuuint32_t box[3]     = {256, RUN / 256, 1};                    // one load moves a whole run (4096 B)
cuuint32_t estr[3]    = {1, 1, 1};
cuTensorMapEncodeTiled(&tmf, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, scratch, dims, strides, box, estr,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
// segment (c0, c1): coordinates {0, c0 * (RUN/256), c1} — the first is always 0 (the box covers the whole dimension)
//   cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes
//       [dst], [tmap, {0, c0*8, c1}], [mbar];      expect_tx = RUN * 2
```
本地编译实测：`CUtensorMap` 在只包含 `<cuda_runtime.h>` 时未定义，需要 `<cuda.h>`；map 由主机侧 driver API `cuTensorMapEncodeTiled` 生成——提交环境的头文件白名单是否允许需另行确认。

## 判据
`cuTensorMapEncodeTiled` 返回成功；`cuobjdump -sass` 里平铺区的 map（rank 3）读作 `UTMALDG.3D` ×1（rank 只能在 SASS 里看到）；落下的字节与源段按字节相同。

## 上游数字
sm_100 GPU 探针：RUN = 2048、C0 = 4、C1 = 3 的平铺区，一条 `.3d` load 搬段 (2, 1)，落下 4096 B 与源段按字节相同。编码器上限：不带 swizzle 时 16 位 box `{256, 8}` 接受、`{512, 1}` 拒绝；8 位 box `{256, 1}` 接受、`{512, 1}` 拒绝（512 B 也被拒，说明上限按元素算不按字节算）；行维 512 同样被拒。没有计时认证（「重排一次再平凡搬运」的收益属于那次重排，条目只认证搬运这一步）。

## 陷阱
- 256 是元素数，不是字节数。
- 拆分要用精确的步长：只有 `(256, run/256)` 配步长 `(1, 256)` 个元素才与一维段按字节相同；别的步长会悄悄改变地址函数，编码器和 ptxas 都不报，只有数值出错。
- 每个调用点多一个恒为 0 的坐标（box 覆盖整个 dim0）。
- 平铺区的重排必须与消费侧的面逐字节一致：在主机侧断言「每个 stage 恰好是一段连续字节」，不要假设。

来源：ForgeKernel `hw_kb/cuda/sm100/tma_flat_restage_box_rank.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针认证（探针未随发布提供，`PROBE PASS max_diff=0.0`，含编码器上限契约与 SASS rank 契约）。
