<!-- tags: gemm, attention, fp8-quant; symptoms: smem-conflict, sync-stall; sm90: partial; evidence: mixed; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# tcgen05_epilogue_t2r_stsm_tma_store：结果从寄存器 → 转 bf16 → 带 swizzle 映像的 smem 暂存面 → `fence.proxy.async` → 会合 → TMA store → bulk group 记账

**适用** 一个 tile 的结果已在各线程的寄存器里（fp32），要以 bf16 写回全局内存，并想用一条 TMA store 代替每线程的全局写。
**SM90** 仅部分可用：条目的第 ① 段（`tcgen05.ld` 从 TMEM 读回、`tcgen05.wait::ld`）是 Blackwell 独有，不适用；第 ②③④ 段（`cvt.rn.bf16x2.f32`、`st.shared.v4`、`fence.proxy.async`、`cp.async.bulk.tensor` store）在本地用 CUDA 12.8 `-arch=sm_90a` 仅编译复核通过，SASS 为 `F2FP.BF16.F32.PACK_AB`、`STS.128`、`UTMASTG.2D`、`UTMACMDFLUSH`。CUTLASS 对应封装：`cute::SM90_TMA_STORE_2D`。

## 症状
- TMA store 写出旧数据 / 半个 tile：缺 `fence.proxy.async` 或缺会合。
- 每个输出行的 16 B 块被打乱：面的 swizzle 映像与 tensor map 的 `CU_TENSOR_MAP_SWIZZLE_*` 不一致。
- 暂存槽被覆盖 / 结果间歇性出错：复用面之前没有 `wait_group.read`。

## 做法
N-major 输出 C（bf16，`[M][64]`），4 个 warp，每个 CTA 一张 `128 × 64` 的暂存面（一个 SW128 原子行宽），线程 = 面的一行（`r = 32*warp + lane`）：
```cpp
// host: tensor map and face use the same swizzle
CUtensorMap mc = make_map_2d(dC, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, M, 64, /*box*/64, 128, CU_TENSOR_MAP_SWIZZLE_128B);

__device__ inline uint32_t sw128(uint32_t off) { return off ^ (((off >> 7) & 7u) << 4); }   // 16 B block number ^= row % 8

// kernel: face = 1024 B-aligned shared address; v[64] = this row's fp32 bits, already in registers
uint32_t p[32];
for (int j = 0; j < 32; ++j)                                          // (2) even columns go into the low half
  p[j] = pack_bf16x2(__uint_as_float(v[2 * j]), __uint_as_float(v[2 * j + 1]));
for (int c = 0; c < 8; ++c)                                           // (3) 8 writes of 16 B = one row of 64 bf16
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "r"(face + sw128(r * 128 + c * 16)), "r"(p[4*c]), "r"(p[4*c+1]), "r"(p[4*c+2]), "r"(p[4*c+3]) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");          // (4) every writing thread, after its last write
asm volatile("bar.sync 1, 128;" ::: "memory");                        //    all rows written
if (threadIdx.x == 0) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"(reinterpret_cast<uint64_t>(&mc)), "r"(face), "r"(0), "r"(m0) : "memory");   // coords = {column, row}
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");           // before exit / releasing the face: everything has landed
}
```
`make_map_2d` 是条目里对 `cuTensorMapEncodeTiled` 的未展开封装；`pack_bf16x2` 条目只给了指令 `cvt.rn.bf16x2.f32 d, hi, lo`（第一个源进高半字），下面这个封装是本页补的、已按上述方式编译复核：
```cpp
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t d; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
```
tensor map 以 `const __grid_constant__ CUtensorMap` 传进 kernel、取其地址作 64 位操作数。本地编译实测：`CUtensorMap` 在只包含 `<cuda_runtime.h>` 时未定义，需要 `<cuda.h>`，且要在主机侧调用 driver API `cuTensorMapEncodeTiled`——提交环境的头文件白名单是否允许需另行确认。

## 判据
`cuobjdump -sass`：每线程 8 条 `STS.128`，一条 `UTMASTG.2D`。输出与载荷按位相等（连续两次 launch）。

## 上游数字
sm_100 GPU 探针：SW128 面与「线性面 + `CU_TENSOR_MAP_SWIZZLE_NONE`」两种设置写出的全局内存都按位等于载荷。同一 kernel 只换面的映像：SW128 面写侧 bank conflict 0、smem 写 wavefront 532；线性面 bank conflict 3584、wavefront 4116；暂存写入段 `%clock64` 中位数 123 对 436 周期。这是该段的读数，没有整核计时认证。

## 陷阱
- 通用代理写 smem、异步代理（TMA）读它，中间必须先 `fence.proxy.async.shared::cta` 再会合。缺 fence = 偶发旧数据；缺会合 = 别的 warp 还没写完 store 就发出去了。每线程每块一次 fence，放在该块最后一次写之后。
- 面的 swizzle 映像必须与 tensor map 一致：SW128 = 16 B 块号 XOR 地址位 [7,10)（行 % 8，行宽 128 B）；box 内行宽必须等于 swizzle 宽度（SW128 → 128 B = 64 个 bf16）。不带 swizzle 的面能编译、能跑、数值正确，只是有写侧 bank 冲突，不报错。
- TMA store 是 bulk async-group，不是 mbarrier：`wait_group.read N` 只等到 smem 被读走（面可复用），不等全局内存落地，所以退出前的 `wait_group 0` 不能省；记账是**每线程**的，只在发 store 的那个线程上 wait。
- 坐标顺序是 `{最内维, 外层维}`：`[tmap, {col, row}]`，与 `cuTensorMapEncodeTiled` 的 dims 顺序一致。

来源：ForgeKernel `hw_kb/cuda/sm100/tcgen05_epilogue_t2r_stsm_tma_store.md`（Apache-2.0）。条目的认证状态：在 CUDA 模式 GPU 探针上重新认证（探针未随发布提供，`PROBE PASS max_diff=0.0`）；认证的是含 TMEM 读回的完整路径，本页只转述其中不依赖 tcgen05 的三段。
