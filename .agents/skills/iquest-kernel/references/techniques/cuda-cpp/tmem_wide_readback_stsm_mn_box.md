<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: partial; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# tmem_wide_readback_stsm_mn_box：累加器 → bf16 → 每 warp 私有的暂存盒时，用 `stmatrix.trans` 一条指令写 4 个 8×8 矩阵，代替逐元素 `st.shared.u16`

**适用** GEMM / attention epilogue，输出在 gmem 里以 MMA 的 M 维为连续维（swap-AB），每个 warp 自己写盒、fence、TMA store，没有跨 warp 会合。
**SM90** 仅部分可用：`stmatrix`（条目给出的 CUTLASS 封装名是 `cute::SM90_U16x8_STSM_T`）、`fence.proxy.async`、SW64 swizzle、每 warp 的 bulk group 不依赖 Blackwell；但条目的核心前提——把读回指令从 `tcgen05.ld.32x32b` 换成 `tcgen05.ld.16x256b` 以得到 m16n8 C fragment 形状——是 TMEM（sm_100）专有。sm_90 上寄存器 fragment 的形状要自己确认，条目没有给 sm_90 的写法。

## 症状

- SASS 里 epilogue 每线程每块有 16 条 `STS.U16`（逐元素写 smem）。
- 想做 16 B 的 smem 写，却发现一个 16 B 段是 8 个相邻 lane 的值、分散在 8 个线程里。

## 做法

机制：寄存器 fragment 的**形状**决定 smem 写指令的宽度。每线程持有「一行、16 列」时，在按 lane 连续的盒上只能逐元素写；每线程持有 m16n8 C fragment 形状（相隔 8 的两个 lane × 相邻两列 × 两个列组）时，可用 `stmatrix.sync.aligned.m8n8.x4.trans.shared.b16`：一条写 4 个 8×8 矩阵，每个矩阵行 = 8 个相邻 lane = 16 B。**不要用 shuffle 做转置**，要换成能直接给出该形状的来源。

条目写法（盒 = 16 行 × 64 B，1 KiB，SW64；`r[i]` 是本线程在矩阵 i 中该行的相邻两个元素）：

```cpp
__device__ inline uint32_t sw64(uint32_t off) { return off ^ (((off >> 7) & 3u) << 4); }   // 16 B block number ^= address bits [7,9)

  // .trans: storage row j of matrix i = TMEM column 8cb+j = box row 8cb+j; within the row, 8 adjacent lanes starting at 16h+8lb
  const int i = lane / 8, j = lane % 8, lb = i & 1, cb = i >> 1;
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(box + sw64((8 * cb + j) * 64 + 32 * h + 16 * lb)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) {
  tma_store_2d(&mct, box, m0 + 32 * w, 16 * blk);            // coords = {m (innermost dimension), n}
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");   // the box from two blocks ago has been read
}
__syncwarp();
// after the loop, lane 0: cp.async.bulk.wait_group 0
```

每 warp 两个私有 1 KiB 盒（双缓冲，`box0 + (blk & 1) * 1024`），tensor map 盒 `{32, 16}`、`CU_TENSOR_MAP_SWIZZLE_64B`。

## 判据

`cuobjdump -sass`：出现 `STSM`，`STS.U16` 归零。其它 setup 写会留下几条普通 `STS`（条目读数 3 条），不要把验收写成「所有 STS = 0」。

## 上游数字

sm_100 probe，两种写法均 `PROBE PASS max_diff=0.0`。NCU 读数：stmatrix 版 `bankconf_st` 0、smem 写指令 20 / wavefront 532；逐元素版 `bankconf_st` 250、写指令 1044 / wavefront 1294。**只认证了写法、数值和指令族，没有性能认证**，没有计时。

## 陷阱

1. `stmatrix.trans` 的寄存器和地址：`r_i` = `pack_bf16x2(偶数列, 奇数列)`，偶数列在低半；矩阵 i 的 8 个**存储行**地址由线程 `8i..8i+7` 提供；`.trans` 转置存储，存储行 j = 原矩阵第 j 列。
2. 带 swizzle 时盒和 tensor map 用同一模式：盒每行 64 B ⇒ `CU_TENSOR_MAP_SWIZZLE_64B`，smem 映像 = 16 B 块号 XOR 地址位 [7,9)；盒基址 1024 B 对齐。
3. 为什么要 swizzle：转置形式下一个 8×8 矩阵的 8 个存储行相隔 64 B，不 swizzle 时模 128 B 只落在 2 个 16 B 槽里。
4. bulk-group 记账是每 warp 的：各自 commit，写盒前 `wait_group.read 1`（双缓冲），退出前 `wait_group 0`。

来源：ForgeKernel `hw_kb/cuda/sm100/tmem_wide_readback_stsm_mn_box.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（`C2-mmajor-ld16x256b-stsm-trans` 等，probe 未随发布包提供）；只认证写法、数值和指令族，不认证性能；架构为 sm_100，未在 sm_90 上认证。
