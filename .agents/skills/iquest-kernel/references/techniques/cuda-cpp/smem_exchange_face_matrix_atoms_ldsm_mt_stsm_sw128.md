<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: partial; evidence: static; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128：16 位交换面用 `ldmatrix.x4.trans` / `stmatrix.x4` 整块读写，代替逐元素 `LDS.U16` / `STS.U16`

**适用** 寄存器里是 m16n8 C fragment 形状（warp 级 `mma.sync` 的 C fragment）的数据，要与一张 K-major `SWIZZLE_128B` 的 16 位 smem 面（TMA 落下的 box 形状）逐元素相遇，或窄化成 bf16 写进这样的面。
**SM90** 仅部分可用：`ldmatrix` / `stmatrix` 指令本身在 sm_90a 下能汇编（本地 CUDA 12.8 仅编译复核，SASS 为 `LDSM.16.MT88.4`、`STSM.16.M88.4`）；但条目两个场景的另一端都是 Blackwell（场景 A 与 `tcgen05.ld.16x256b` 的 TMEM fragment 相遇，场景 B 的面由 UMMA 通过描述符读作 B 操作数），这部分不适用。条目没有说这张面能否给 sm_90 的 `wgmma` 用。

## 症状
面与累加器 / C fragment 逐元素相遇，实现却按元素下标读写：SASS 循环体里 `LDS.U16` / `STS.U16` 的条数约等于每线程的元素数。

## 做法
判据是**fragment 形状决定用哪个矩阵原子**：每线程两行（相隔 8）、相邻两列、8 列一组的 m16n8 C fragment 形状，与 `ldmatrix.x4(.trans)` / `stmatrix.x4` 散布的形状按位同构。

读（面 64 行 r × 64 列 c，c 连续；转置读）：
```cpp
__device__ inline uint32_t sw128(uint32_t off) { return off ^ (((off >> 7) & 7u) << 4); }
// warp w takes lane segment (= the face's columns) c0 = 16w..+15 and rows 0..15; matrix i = lb + 2*cb
const int c0 = 16 * w, i = lane / 8, j = lane % 8, lb = i & 1, cb = i >> 1;
uint32_t r[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
             : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
             : "r"(face + sw128((8 * cb + j) * 128 + (c0 + 8 * lb) * 2)));   // thread 8i+j supplies the j-th storage row of matrix i
// result: half word hh of r[q] (low half = 0) = face[r = 8*cb + 2*(t%4) + hh][c = c0 + 8*lb + t/4], q = lb + 2*cb
```
写（B 面 64 行 n × 64 列 k，k 连续；warp w 持有 n = 16w..16w+15 的 C fragment：线程 t 的行是 `t/4` 和 `t/4+8`，一对元素起于列 `8kt + 2(t%4)`；不转置）：
```cpp
for (int jp = 0; jp < 4; ++jp) {                      // two k8 blocks at a time
  uint32_t r[4];
  for (int i = 0; i < 4; ++i) {                       // matrix i: nb = i&1 (row +8), kt = 2jp + (i>>1)
    const int nb = i & 1, kt = 2 * jp + (i >> 1);
    const int n = 16 * w + 8 * nb + lane / 4, k = 8 * kt + 2 * (lane % 4);
    r[i] = pack_bf16x2(B(n, k), B(n, k + 1));         // even k goes into the low half
  }
  const int i = lane / 8, j = lane % 8, nb = i & 1, kt = 2 * jp + (i >> 1);
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(sB + sw128((16 * w + 8 * nb + j) * 128 + kt * 16)), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // then sync, before an async-proxy consumer reads the face
```
`pack_bf16x2`、`B(n, k)` 是条目里未展开的辅助函数。CUTLASS 对应封装名：`cute::SM75_U16x8_LDSM_T`、`cute::SM90_U32x4_STSM_N`（同样的 PTX 写法）。

## 判据
`cuobjdump -sass`：读处 1 条 `LDSM`，写处每 warp 4 条 `STSM`，循环体里不再有成串的 `LDS.U16` / `STS.U16`。正确性必须用**非对称载荷**验（面值是坐标的函数，每个 (r, c) 不同）。

## 上游数字
sm_100 GPU 探针：场景 A 4 warp × 32 线程 × 4 寄存器 × 2 半字，对 `.16x256b` 映射 0 处不符，SASS 1 条 `LDSM`；场景 B 4 条 `STSM` 写面、UMMA 经描述符读，两次 launch 按位精确。没有计时认证；条目明确说它不保证 bank conflict 随之下降。

## 陷阱
- `.trans` 放在「面里连续的那一维对应寄存器的行」的一侧：选错成员不报错，数值全错。
- 线程 `8i + j` 提供矩阵 i 第 j 个**存储行**的地址，16 B 对齐；swizzle 映像按存储行号（面的行）算，不是寄存器的行。
- 一个线程每列只有一个 16 位元素的 fragment（条目里的 `.32x32b`）没有矩阵原子可配，只能逐元素。
- 对称或常数载荷看不出转置错、块互换、半字颠倒。

来源：ForgeKernel `hw_kb/cuda/sm100/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md`（Apache-2.0）。条目的认证状态：在 CUDA 模式 GPU 探针上重新认证（探针未随发布提供，`PROBE PASS max_diff=0.0`）；只认证了双射和指令族，不保证 bank conflict 计数下降。
