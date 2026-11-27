<!-- tags: gemm, attention; symptoms: none; sm90: partial; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core, async-pipeline, cluster; h20: untested -->
# tma_3d_operand_box_2cta：一个 stage 沿连续维跨 n 个 SW128 原子时，把连续维切成 `(64, n)` 的 rank-3 map，一条 `UTMALDG.3D` 搬完

**适用** 用 tensor map TMA（`cp.async.bulk.tensor`）把 16 位操作数搬进 `SWIZZLE_128B` 的 smem 面，且每个 stage 的 `BK = 64·n`（跨 n 个 swizzle 原子）。
**SM90** 仅部分可用：rank-3 map 加 `.3d` 的 load 在本地用 CUDA 12.8 `-arch=sm_90a` 仅编译复核通过（SASS `UTMALDG.3D` ×1）；条目名字里的 2CTA 部分（给字符串加 `.cta_group::2` → `UTMALDG.3D.2CTA`、交给 leader 的 barrier）是 Blackwell 的 CTA 对，不适用。

## 症状
SASS 里每个操作数每个 stage 有 n 条 `UTMALDG.2D.*`。或者想把 SW128 的 box 内维开到 128 个 16 位元素（256 B），编码器直接拒绝。

## 做法
SW128 的 tensor map 要求 **box 内维 × 元素字节 ≤ 128 B**。在描述符里把连续维切成两维：dim0 = 原子内的 64 个元素（连续），dim1 = 行，dim2 = 第几个原子（步长 128 B）；box 写 `{64, rows, n}`。box 按 dim0 → dim1 → dim2 的顺序铺进 smem，正好是「n 个原子逐个叠放」的面，与 n 次 rank-2 load（目的地址相隔 `rows × 128 B`）落下的字节按位相同。
```cpp
// X: R rows x K columns of 16-bit, K contiguous (row pitch K*2 B). BK = 128 = two SW128 atoms.
// rank-2 (control): dims {K, R}, strides {K*2}, box {64, 64} -> one .2d per atom per stage
// rank-3 (this entry): dims {64, R, K/64}, strides {K*2 (row), 128 (next atom)}, box {64, 64, 2}
cuuint64_t dims[3]    = {64, (cuuint64_t)R, (cuuint64_t)(K / 64)};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};      // dim2's stride may be smaller than dim1's
cuuint32_t box[3]     = {64, 64, 2};
cuuint32_t estr[3]    = {1, 1, 1};
cuTensorMapEncodeTiled(&tm3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, strides, box, estr,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                       CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

__device__ __forceinline__ void tma3d(uint32_t dst, uint64_t tmap, int c0, int c1, int c2, uint32_t mbar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar) : "memory");
}
// one stage: coordinates {0, row0, k_stage * 2}; expect_tx is still 64 x 128 x 2 B = 16 KB (same as two .2d)
tma3d(stage_base /*1024 B aligned*/, (uint64_t)&tm3, 0, row0, kt * 2, full_bar);
```
本地编译实测：`CUtensorMap` 在只包含 `<cuda_runtime.h>` 时未定义，需要 `<cuda.h>`；map 由主机侧 driver API `cuTensorMapEncodeTiled` 生成——提交环境的头文件白名单是否允许需另行确认。

## 判据
`cuobjdump -sass`：两次 rank-2 load 读作 `UTMALDG.2D` ×2，一次 rank-3 load 读作 `UTMALDG.3D` ×1。数值看不出 rank。按条数验收前先确认生产者循环的展开倍数，静态条数要除以它。

## 上游数字
sm_100 GPU 探针：同一个 64 行 × 128 列 16 位 tile，两次 rank-2 与一次 rank-3（map dims {64, 256, 2}、strides {256 B, 128 B}、box {64, 64, 2}）落下的字节都等于 SW128 期望值。编码器：SW128 + 16 位，box `{64, 8}` 接受，`{128, 8}`（256 B）返回 `CUDA_ERROR_INVALID_VALUE`。
发射侧：生产者把每个操作数的多次 rank-2 合并成一次 rank-3 后，wrap 段从 210.9 降到 122.4 周期；**但整核没有收益**：一个 pair GEMM gate 0.0136 → 0.0136 ms（持平），另一个单 CTA GEMM 同 job A/B 里 rank-3 慢 1.00%，第三个 kernel 跨 job +0.85%。

## 陷阱
- 这不是供数侧的提速手段：字节数不变，只减少生产者每 stage 的发射条数；生产者发射数不在关键路径上时省一半 TMA 指令买不到时间。
- PTX 的 rank 后缀必须与 map 的 rank 一致：rank-3 map 配 `.3d` 和三个坐标。
- smem 面和 `expect_tx` 都不变。
- 切出来的子维 = 一个 swizzle 原子沿连续维的元素数：SW128 + 16 位是 64；SW64 / SW32 的 32 / 16 未认证。

来源：ForgeKernel `hw_kb/cuda/sm100/tma_3d_operand_box_2cta.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针认证（探针未随发布提供，`PROBE PASS max_diff=0.0`，含 SASS 契约与编码器上限契约）。
