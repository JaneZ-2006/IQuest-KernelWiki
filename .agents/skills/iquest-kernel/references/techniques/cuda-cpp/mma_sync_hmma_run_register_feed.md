<!-- tags: gemm, attention; symptoms: none; sm90: partial; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core; h20: untested -->
# mma_sync_hmma_run_register_feed：寄存器喂数的 `mma.sync`（`HMMA.16816.F32`）串在 SASS 里为什么长那样——累加器距离、A 四元组落位与 `MOV`、展开与滚动

**适用** 用 `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` 且操作数来自寄存器（smem 或 global 直读）的小 GEMM / 注意力 kernel。主要用来读 SASS、排除假嫌疑，**不是现成的提速杠杆**。
**SM90** 仅部分可用：`mma.sync`、`ldmatrix`、`ld.shared.v4` 在 sm_90 上有；条目里用 `ld.global.v8`（256 位 global load，`LDG.*.256`）喂 A 的那部分是 Blackwell 专有。所有 SASS 形态和周期是在 sm_100（B200）上观察的，sm_90 上要重读。

## 症状
- 每条 `HMMA` 前有成组的 `MOV` / `IMAD.MOV.U32`，源寄存器是 `LDS.128` 的目的寄存器：A 四元组是用按行的 LDS 拼出来的。
- HMMA 串直线展开，跨度内的搬移数与 HMMA 数同量级。
- 想靠改源码里 (i, n) 扫描顺序或给 `mma.sync` 加 `volatile` 来改 SASS 里的 HMMA 顺序 / `.reuse`（控制不了）。

## 做法
```cpp
__device__ __forceinline__ void hmma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                     uint32_t b0, uint32_t b1) {          // 不加 volatile
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void lds128(uint32_t a, uint32_t (&w)[4]) {
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t (&w)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(a) : "memory");
}
// (2a) 按行 LDS：四元组交错 row g 与 row g+8 -> 每个四元组 4 条 MOV
lds128(row_g, lo); lds128(row_g8, hi);
hmma(acc, lo[2*j], hi[2*j], lo[2*j+1], hi[2*j+1], bw[2*j], bw[2*j+1]);
// (2b) 四元组原生布局：smem 里每 lane 每 k16 步 16 B = {a0, a1, a2, a3}（写 smem 的一方用 st.shared 交错好）
lds128(sm + ((blk * KSTEPS + j) * 32 + lane) * 16, q);
hmma(acc, q[0], q[1], q[2], q[3], bw[2*j], bw[2*j+1]);
// (2c) ldmatrix.x4：B 也必须用标准片段映射
const int row = 16 * blk + (lane & 7) + ((lane >> 3) & 1) * 8, col = 16 * j + (lane >> 4) * 8;
ldsm_x4(sm + row * PITCH + col * 2, q);
hmma(acc, q[0], q[1], q[2], q[3], b0_std, b1_std);
// (1)(3) 滚动循环、运行期 trip（nrep 是 kernel 参数），体内全展开；D 个独立累加器 -> 同累加器距离 = D
#pragma unroll 1
for (int r = 0; r < nrep; ++r)
#pragma unroll
  for (int d = 0; d < D; ++d) hmma(acc[d], a[d % QA][0], a[d % QA][1], a[d % QA][2], a[d % QA][3], b[d % QB][0], b[d % QB][1]);
```

## 判据
`cuobjdump -sass`：同累加器距离 = HMMA 子序列里两条目的寄存器相同的 HMMA 之间隔几条；窗口内搬移数 = `MOV*` / `IMAD.MOV*` / `PRMT` / `UMOV` 条数（按行 LDS ≥ 16，原生四元组 / `ldmatrix` ≤ 8）；`LDS` / `LDSM` 仍是每四元组一条；`LDL` / `STL` 必须为 0。

## 上游数字
B200，同作业读数（**非认证项，不认证任何整核收益**）。
- cycles/HMMA 随 D（1 warp/SMSP）：D=1 24.21，2 14.11，3 12.41，4 11.06，8 9.53，16 8.84；2 warp/SMSP（按 SMSP 计）：D=1 12.10，2 9.05，D ≥ 3 饱和在约 8。
- A 落位（窗口搬移 / cycles/HMMA）：按行 `LDS.128` 49 / 9.10；原生四元组 7 / 8.33；`ldmatrix.x4` 7 / 8.33。
- 直线展开且操作数已在寄存器：跨度内搬移 232，窗口 1562 cycles；同一段放进运行期 trip = 1 的滚动循环：搬移 **0**，1381 cycles。
- 整核（同类 kernel，同作业 new/old 几何均值）：6 种扫描顺序 0.9999–1.0000；每条 HMMA 后加 `__syncwarp()` 1.0041–1.0066；整段放进滚动循环 0.9951；把窗口搬移清零（186 → 0）小实例 1.0000、大实例 1.296×（更慢）。原生四元组布局和 `ldmatrix.x4` 没有整核测量。

## 陷阱
- 按行的 `ld.shared.v4` 永远拼不出四元组（四元组交错 row g 与 g+8）；改 load 顺序、加 `volatile` 都去不掉这组搬移。TMA 也产不出原生四元组布局（`boxDim[0] * elementSize` 须为 16 B 的倍数）。
- 滚动循环必须是真循环：编译期常量 trip = 1 会被删掉变回直线代码；体内 (k, i, n) 仍要全展开，否则寄存器数组下标非常量会掉进本地内存（先查 `LDL/STL`）。滚动体零搬移只在操作数循环不变时成立。
- `ldmatrix` 规定了 K 映射，B 侧必须用同一物理 K 排列，否则数值错；每个 `ldmatrix` 行地址 16 B 对齐。
- `asm volatile` 不是 ptxas 的调度屏障；只改 (i, n) 而 k 保持最外层结果逐位不变，把 k 移进内层会改变 fp32 累加顺序。CRT 旋转要求 gcd(MI, NG) = 1。

来源：ForgeKernel `hw_kb/cuda/sm100/mma_sync_hmma_run_register_feed.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式四个 GPU 探针 PROBE PASS，认证的是数值和静态 SASS 形态；周期表是同作业事实读数，不是认证项，测试过的改动没有一个显示出整核收益。
