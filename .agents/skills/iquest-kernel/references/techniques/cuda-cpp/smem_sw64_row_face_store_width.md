<!-- tags: gemm, attention, fp8-quant; symptoms: smem-conflict; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# smem_sw64_row_face_store_width：lane = 行、行距 64 B 的 `SWIZZLE_64B` 暂存面，每个 lane 每次要写满 16 B，逐字窄写是 4 路 bank 冲突

**适用** 16 位数据的输出暂存面，布局为 lane = 行、行距 64 B（每行 32 个 16 位元素 = 一个 64 B 的 TMA box 行）、`SWIZZLE_64B`，写完交给 TMA store。
**SM90** 可用：只用 `st.shared.u32` / `st.shared.v4.b32` 和地址算术；本地 CUDA 12.8 `-arch=sm_90a` 仅编译复核，两种写法分别得到 `STS` ×16 和 `STS.128` ×4。冲突计数与周期数是 sm_100 上的读数。

## 症状
源码或 SASS 里：每个 lane 写自己那一行，每次一条 `st.shared.u32`（`STS`）或更窄，一行 16 条。条目的触发信号本身是 Nsight Compute 的写侧 bank conflict 计数（我们拿不到），所以按写法形状判断。

## 做法
`w[]` 是这一行已经打包好的 16 个 32 位字（32 个 16 位元素）：
```cpp
// SWIZZLE_64B: the 16 B block number (address bits [4,6)) XOR address bits [7,9)
__device__ __forceinline__ uint32_t sw64(uint32_t off) { return off ^ (((off >> 7) & 3u) << 4); }

// face: shared address of this warp's staging face (__cvta_generic_to_shared), 1024 B aligned; lane = row, 64 B row pitch
// narrow writes (conflicting): 16 writes of 4 B per lane
#pragma unroll
for (uint32_t j = 0; j < 16; ++j)
  asm volatile("st.shared.u32 [%0], %1;" :: "r"(face + sw64(lane * 64 + j * 4)), "r"(w[j]) : "memory");

// 16 B writes (conflict-free): 4 writes of 16 B per lane, laying down exactly the same bytes as above
#pragma unroll
for (uint32_t c = 0; c < 4; ++c)
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "r"(face + sw64(lane * 64 + c * 16)), "r"(w[4*c]), "r"(w[4*c+1]), "r"(w[4*c+2]), "r"(w[4*c+3]) : "memory");
```
两种写法落下的字节完全相同，tensor map 不用改。原因：SW64 只置换 16 B 块，不动块内的字；第 j 条 warp 级 `st.shared.u32` 的 bank 号 = `16·(lane & 1) + (j ⊕ 4·((lane >> 1) & 3))` 只有 8 个不同值，32 个 lane 就是 4 路冲突。一次写 16 B 时每 8 个 lane 是一个 128 B 相位，`(lane & 1, (lane >> 1) & 3)` 正好覆盖 8 个 16 B 槽。

## 判据
`cuobjdump -sass`：该段是每 lane 4 条 `STS.128`，不再是 16 条 `STS`。面的字节与改前按位一致（或下游 TMA store 的结果不变）。

## 上游数字
sm_100 GPU 探针（4 个 warp 各写一张 2048 B 的面，重复 64 次）：`st.shared.u32` 4096 条写指令、16384 个 wavefront（每条 4 个）、写侧 bank conflict 12288；`st.shared.v4.b32` 1024 条写指令、4096 个 wavefront（每条 4 个 = 16 B 写的理想值）、bank conflict 0。`%clock64`：每次重复 258.8 对 75.5 周期。两种写法的 2048 个字都等于主机算的 SW64 映像。这是写入段的读数，不是整核计时认证。

## 陷阱
- 推广到其它 swizzle（「swizzle 按 16 B 粒度置换，所以 lane = 行时每次要写满 16 B」）是条目由地址代数推出的，探针只测了 SW64。
- v4 写要求地址 16 B 对齐：`sw64` 只翻转位 [4,6)，保持对齐；面基址要 1024 B 对齐（与 TMA 解释 swizzle 的相位一致）。
- 冲突读数变低不等于整核更快：换之前在自己的 kernel 上做同一次评测内的 A/B。

来源：ForgeKernel `hw_kb/cuda/sm100/smem_sw64_row_face_store_width.md`（Apache-2.0）。条目的认证状态：在 CUDA 模式 GPU 探针上重新认证（探针未随发布提供，`PROBE PASS max_diff=0.0`），字节与冲突读数在该 CUDA 探针上重新取得。
