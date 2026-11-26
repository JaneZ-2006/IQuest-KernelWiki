<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# mbarrier_wait_encoding：mbarrier 等待的三种编码（带 hint 的 try_wait / 无 hint 的 try_wait / test_wait 自旋）怎么选

**适用** 生产者等 empty、消费者等 full 的 mbarrier 环，且等待**经常真的发生**（每拍都要等对方）。
**SM90** 可用：`mbarrier.try_wait / test_wait` 在 Hopper 上有；PTX → SASS 的对应和计时是在 sm_100（B200，nvcc 13.1）上观察的，sm_90 上要重读。

## 症状
SASS 里等待点是 `SYNCS.PHASECHK.TRANS64.TRYWAIT` → `@!P0 NANOSLEEP.SYNCS 0x989680` → `@!P0 SYNCS.PHASECHK.TRANS64`：这是带挂起 hint 的写法。或用了 CUTLASS 的 barrier 封装（如 `cutlass::arch::ClusterBarrier::wait`），其 try_wait 可能带 hint（在头文件里 grep `0x989680`）。

| 写法 | PTX | SASS |
|---|---|---|
| 带 hint | `mbarrier.try_wait.parity.shared::cta.b64 p, [bar], par, hint_ns;` | `TRYWAIT` + `NANOSLEEP.SYNCS` + 普通 `PHASECHK` |
| 无 hint | `mbarrier.try_wait.parity.shared::cta.b64 p, [bar], par;` | 只有 `SYNCS.PHASECHK.TRANS64.TRYWAIT` |
| test_wait | `mbarrier.test_wait.parity.shared::cta.b64 p, [bar], par;` | 只有普通 `SYNCS.PHASECHK.TRANS64` |

## 做法
「等到 phase 完成」的循环用无 hint 的 try_wait：
```cpp
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
// 一次性查询，调用方自己写循环：while (!mbar_try_wait(bar, ph)) {}
__device__ __forceinline__ uint32_t mbar_try_wait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok;
}
```
「看一眼、没好就去干别的」的一次性探测必须把 `try_wait` 换成 `mbarrier.test_wait.parity`（纯查询，从不挂起）。

## 判据
`cuobjdump -sass` 数 `NANOSLEEP`：只有带 hint 的写法才有（上游四种写法计数 2/0/0/0）；无 hint 的只有 `TRYWAIT`，test_wait 只有不带 `.TRYWAIT` 的 `PHASECHK`。数值探针看不出区别（四种写法逐位相同）。

## 上游数字
B200，2 槽乒乓，148 CTA × 2 warp，每次握手两侧各等一次，同一作业 20 次 launch 中位数（ns/握手）：带 hint 0x989680 的 label 循环 **185.1**；无 hint 的 label 循环 **94.4**；C++ `while` 包一次性无 hint try_wait **91.7**；C++ `while` 包一次性 test_wait **177.6**。这是每次都真等的微基准，**不是整核收益**，整核收益未认证。等待很少真发生时（生产者领先够多、stage 够深）三种写法无可测差别，需要同作业 A/B。

## 陷阱
- parity 约定（新 barrier，count=1）：到达前等 parity 1 立即为真、parity 0 为假；一次 arrive 完成 phase 0 后反过来。所以生产者等 empty 从 parity 1 起，消费者等 full 从 parity 0 起，生产者前 S 次等待自然通过。
- 一次性 try_wait 在 phase 未完成时也会挂起（约 7.8k cycles，与 hint 无关），当探测用会卡住调用者。
- asm 必须 `volatile` 且带 `"memory"` clobber，否则编译器可能把等待前后的 smem 读写挪过等待点。
- label 用 `{ }` 包住；parity 用 `"r"` 寄存器操作数，由调用方维护 `phase ^= 1`。

来源：ForgeKernel `hw_kb/cuda/sm100/mbarrier_wait_encoding.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 4 条契约全部 PROBE PASS（四种写法数值正确且确定、PTX → SASS 指令族对应、新 barrier 的 parity 约定）；计时来自乒乓微基准，整核收益未认证，cluster 作用域的等待未覆盖。
