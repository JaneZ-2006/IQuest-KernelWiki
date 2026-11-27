<!-- tags: gemm, attention, any; symptoms: sync-stall, branch-loop; sm90: partial; evidence: neutral; bound: compute; role: diagnostic; needs: async-pipeline; h20: untested -->
# mbarrier_ring_unrolled_const_addr：把 S 槽 mbarrier 环的生产者按 S 手工展开，stage 变编译期常量，barrier/槽地址折成「基址+立即数」

**适用** 用 `cp.async.bulk`（或 tensor TMA）+ mbarrier 环把数据从 global 分批搬进 smem 的生产者/消费者管线。
**SM90** 仅部分可用：1D `cp.async.bulk` + mbarrier 环在 Hopper 上有；条目里 `cta_group::2` 成对 tensor-TMA（`UTMALDG.*.2CTA`）那一半是 Blackwell 专有，不适用。SASS 读数是在 sm_100 上观察的，sm_90 上要重读。

## 症状
生产者循环写成 `#pragma unroll 1` + 运行期 `s / ph`：循环体里 `SYNCS.PHASECHK` 的地址操作数没有立即数（`[R..+URZ]`），回边前有 `ISETP` + `SEL` 做 stage 回绕（`if (++s == S) { s = 0; ph ^= 1; }`）。

## 做法
外层按「轮」保持滚动，内层按 S 展开，phase 每轮末翻一次；余数 `K % S` 用同样展开、带 `if (s < rem)` 守卫的尾部。
```cpp
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// s 在展开点是常量；a0/b0/full0/empty0 在循环外各用 __cvta_generic_to_shared 算一次（32 位地址）
__device__ __forceinline__ void prod_step(uint32_t a0, uint32_t b0, uint32_t full0, uint32_t empty0,
                                          const int* ga, const int* gb, int k, int s, uint32_t ph) {
  mbar_wait(empty0 + 8 * s, ph ^ 1u);                 // 新环：第一轮立即通过
  const uint32_t fb = full0 + 8 * s;
  mbar_arrive_expect_tx(fb, A_BYTES + B_BYTES);       // 先 arm（bytes = 本拍各拷贝之和），再发拷贝
  bulk_g2s(a0 + s * A_BYTES, ga + (size_t)k * (A_BYTES / 4), A_BYTES, fb);
  bulk_g2s(b0 + s * B_BYTES, gb + (size_t)k * (B_BYTES / 4), B_BYTES, fb);
}
// (a) 按轮：K 运行期
const int R = K / S, rem = K - R * S;
uint32_t ph = 0;
#pragma unroll 1
for (int r = 0; r < R; ++r) {
#pragma unroll
  for (int s = 0; s < S; ++s) prod_step(a0, b0, full0, empty0, ga, gb, r * S + s, s, ph);
  ph ^= 1u;
}
#pragma unroll
for (int s = 0; s < S - 1; ++s)
  if (s < rem) prod_step(a0, b0, full0, empty0, ga, gb, R * S + s, s, ph);
// (b) 全展开：KT、S 都是编译期常量
#pragma unroll
for (int k = 0; k < KT; ++k) prod_step(a0, b0, full0, empty0, ga, gb, k, k % S, (k / S) & 1);
```
`mbar_wait` 用无 hint 的 try_wait 循环（见 `mbarrier_wait_encoding`）。

## 判据
`cuobjdump -sass`：`SYNCS.PHASECHK` 和拷贝指令的 barrier 操作数带立即数且每个 stage 不同（上游读到 `[R20+URZ+0x8]`、`[R20+URZ+0x10]` …）；基址落在 `R` 还是 `UR` 不作判据。拷贝点数 = 每拍拷贝数 × 编译期 stage 数：滚动 2，按轮 2 × (2S − 1)，全展开 2 × K。

## 上游数字
B200、CUDA 模式探针（1 CTA × 64 线程，每拍两个拷贝）：发射段（wait 返回 → 本拍最后一个拷贝发出）滚动 160.0 cycles/拍，按轮 120.5–128.6，全展开 119.0–120.8，短约 20–25%；但生产者等 empty 相应变长（90.7 → 143.6 / 152.5），**kernel 时间持平或互有胜负**（10.88–13.25 µs）。同类整核三次落地都在噪声内（0.0149 → 0.0150、0.0143 → 0.0142、0.0136 → 0.0136 ms）。整核收益未认证。

## 陷阱
- 地址必须写成「基址 + 常量 × stage」；写成循环内取的指针 `&bar[s]`、运行期数组或运行期取模，展开后仍是寄存器地址。
- phase 只在轮末翻；内层不能再有 `if (++s == S)`。尾部 stage 从 0 起、沿用最后一轮翻过的 phase；全展开时 phase = `(k / S) & 1`。翻错要么挂死，要么读到上一圈的槽（静默出错）。
- 生产者和消费者对同一 k 必须算出相同的 (stage, phase)；`K % S != 0` 时重点查尾部。只展开一侧可以。
- 消费者慢、生产者本来就在等 empty 时，省下的周期只会变成等待；在 wait 前用空 `asm volatile` 钉寄存器不省周期（210.7 vs 210.9）。

来源：ForgeKernel `hw_kb/cuda/sm100/mbarrier_ring_unrolled_const_addr.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式三个探针全部 PASS（max_diff=0.0），认证的是数值、SASS 形态和发射段周期；整核收益未认证。
