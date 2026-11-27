<!-- tags: gemm, attention; symptoms: spill, smem-conflict; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# cfrag_epilogue_stmatrix：WGMMA fp32 累加器降成 fp16，用 `stmatrix.x4` 无冲突写进 swizzle SMEM 再 TMA store

**适用** 手写 CUDA 的 WGMMA kernel 尾段：「累加器 → SMEM → 批量拷出」的任何 epilogue。
**SM90** 需 sm_90a：`stmatrix` 是 sm_90 指令，但寄存器↔坐标双射是 `wgmma.m64nNk16.f32` 输出布局的，出口是 TMA store。

## 症状
- `cuobjdump -sass` 里 epilogue 有 `LDL`/`STL`，且寄存器预算手段（`setmaxnreg` 等）用尽后数量不变：累加器数组被**动态下标**访问，ptxas 把整个数组降到 local memory。
- C-frag→SMEM 用标量 2B/4B 逐格 store，或 SMEM 是不带 swizzle 的 row-major（条目的 NCU 判据是 store 侧 bank conflict 高而 load 侧≈0，我们拿不到，只能看源码形态）。

## 做法
机制 A：`acc` 只用编译期常量下标（`#pragma unroll` + constexpr 界，helper `__forceinline__`、tile 号是编译期常量或模板参数）。
机制 B：寄存器里先 `__floats2half2_rn` 成对降精度，再每 lane 一次 16B 的 `stmatrix.x4`，写入 128B XOR-swizzle 布局；TMA store 描述符配 `CU_TENSOR_MAP_SWIZZLE_128B`。代表形状：1 个 warpgroup（128 线程）处理一个 64×64 fp16 epi-tile。

```cuda
//   reg 4j+q of lane l, warp w  ->  row = w*16 + (l>>2) + 8*(q>>1)
//                                   col = 8*j + 2*(l&3) + (q&1)
__device__ __forceinline__ void stmatrix_x4(
    uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
}

float acc[32];                       // from WGMMA; every index here must be static
const uint32_t base = smem32(tile);           // tile: 1024B-aligned SMEM fp16[64][64]
const int rr = l & 7, hi = (l >> 3) & 1;
const int row_a = w * 16 + hi * 8 + rr;       // the SMEM row this lane addresses
#pragma unroll
for (int j2 = 0; j2 < 4; j2++) {
    uint32_t r[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        __half2 h2 = __floats2half2_rn(acc[8*j2 + 2*k], acc[8*j2 + 2*k + 1]);
        r[k] = *reinterpret_cast<uint32_t*>(&h2);
    }
    int chunk = 2 * j2 + (l >> 4);            // 16B chunk column index
    uint32_t addr = base + row_a * 128u + ((uint32_t)(chunk ^ (row_a & 7)) << 4);
    stmatrix_x4(addr, r[0], r[1], r[2], r[3]);
}
__syncthreads();
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if (tid == 0) {
    // tC descriptor: FLOAT16, 2D, box=(64,64), CU_TENSOR_MAP_SWIZZLE_128B
    tma_store_2d(&tC, tile, gmem_col, gmem_row);
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
```
（`smem32`、`tma_store_2d`、`l`/`w`/`tid` 是条目里未展开的 helper / 变量；`__half2` 需要 `<cuda_fp16.h>`，平台 include 白名单未确认。）

无冲突的原因：`stmatrix.x4` 的每 8 个 lane 寻址同一 chunk 列的 8 个不同行，`chunk ^ (row%8)` 把它们散到 8 个不同的 16B bank 组；每 warp 512B，4 个 wavefront 写完。

## 判据
`cuobjdump -sass out.so | grep -c 'LDL\|STL'` = 0。数值用往返探针验证：已知 ramp → stmatrix → 读回 / TMA store → 与参考比对，`max_diff==0` 才算成立。

## 上游数字
没有计时认证。认证探针只验证了布局（ramp C-frag → stmatrix → SMEM 原始转储对照 swizzle 公式；TMA store → GMEM 对照 row-major）；128B swizzle 半字公式由另一个探针认证（PASS）。

## 陷阱
- **一个** `acc[运行时值]`（典型：外层 epi-tile 循环没 `#pragma unroll`）就让整个数组降到 local memory，编译器不做部分驻留。
- 两端 swizzle 必须是同一双射（半字下标 `r*64 + ((c/8)^(r%8))*8 + (c%8)`，行距 128B）；一端 swizzle 一端 `SWIZZLE_NONE` → GMEM 数据静默错位、不报错。tile 基址 1024B 对齐，行宽必须正好 128B（fp16 × 64 列），更宽的输出按 64 列切片循环。
- stmatrix 是 generic proxy 写、TMA store 是 async proxy 读：中间必须 `fence.proxy.async.shared::cta`，多 warp 写同一缓冲时 fence 前还要 `__syncthreads()`；漏掉是偶发的陈旧读。
- `cp.async.bulk.commit_group` 之后，`cp.async.bulk.wait_group N` 放行前不能覆写该缓冲（单缓冲 `wait_group 0`，K 缓冲轮转 `wait_group K-1`）。reg k 对应「由 lane 8k..8k+7 提供地址」的矩阵，矩阵内 `row=l>>2, col=2*(l&3)`，记反同样静默错位。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cfrag_epilogue_stmatrix.md`（Apache-2.0）。条目的认证状态：布局由 GPU 往返探针认证（探针未随发布包含）；无 bank conflict 一项条目要求落地后自行用 NCU 确认。
