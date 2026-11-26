<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: partial; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# mbarrier_wait_scope：按 barrier 逐个选 mbarrier wait/arrive 的 `.sem.scope`，别让 cluster 作用域的 acquire 把 L1 冲掉

**适用** 用了 thread block cluster、并且全核共用一个写死 `.acquire.cluster` 的 `mbar_wait` 封装的 kernel。
**SM90** 仅部分可用：cluster、`mapa`、`mbarrier` 的 `.cta/.cluster` 作用域在 Hopper 上有；条目里 `tcgen05.commit` 一行是 Blackwell 专有。SASS 足迹和周期是在 sm_100（B200）上观察的，sm_90 上要重读。

## 症状
- `SYNCS.PHASECHK.TRANS64.TRYWAIT` 后面紧跟 `CCTL.IVALL`（每个等待点一条），等待之后还有普通 global load。
- 本 CTA 内的 arrive 旁边有 `MEMBAR.ALL.GPU` / `ERRBAR` / `CGAERRBAR`：那条 arrive 写成了 `.release.cluster`。

## 做法
默认用 `.acquire.cta`（不写 `.sem.scope` 的 `try_wait` 就是它）；只在「另一个 CTA 用普通 store 写数据、再 `arrive.release.cluster` 到本 CTA 的 barrier」这种等待上用 cluster。
```cpp
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred P1;\n"
                 "WAIT_%=:\n\t"
                 "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n\t"
                 "@!P1 bra WAIT_%=;\n\t}"
                 :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_acq_cluster(uint32_t bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred P1;\n"
                 "WAIT_%=:\n\t"
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n\t"
                 "@!P1 bra WAIT_%=;\n\t}"
                 :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t cluster_bar) {   // cluster_bar = mapa(本地地址, 目标 rank)
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(cluster_bar) : "memory");
}
```
| 谁完成 barrier | 等待之后做什么 | 用哪种 wait |
|---|---|---|
| TMA / `cp.async.bulk` 的 `complete_tx`（含别的 CTA 发起、写进本 CTA smem 的 bulk 拷贝） | 读这些异步写入的 smem | `.acquire.cta` |
| 本 CTA 线程的 `mbarrier.arrive`（`.release.cta`） | 读写本 CTA 的 smem | `.acquire.cta` |
| **别的 CTA** `arrive.release.cluster`，发布它的普通写（`st.shared::cluster`） | 读这些写 | `.acquire.cluster` |
| **别的 CTA** 远程 arrive 表示「我读完了，可以覆盖」 | 覆盖对方读过的内存 | `.acquire.cluster` |

## 判据
`cuobjdump -sass`：热环的 `TRYWAIT` 附近不应再有 `CCTL.IVALL`（上游 4 槽环：`.acquire.cta` 和默认写法 0 条，`.acquire.cluster` 4 条）；保留 cluster 作用域的一次性等待旁边有它是正常的。`.release.cta` 的 arrive 只应是 `SYNCS.ARRIVE.TRANS64.A1T0`，没有 `MEMBAR`。

## 上游数字
B200、cluster = 2、`%clock64` 中位数（cycles，`.acquire.cta` / 默认 / `.acquire.cluster`）：环，消费者每 stage 424.5 / 424.5 / 426.6；乒乓，等待方不访存 106.1 / 106.1 / 107.1；乒乓，每次等待后读 8 个驻留 L1 的 global 字 147.1 / 147.2 / **407.2**。代价落在等待之后的 global load 上（`CCTL.IVALL` 使本 SM 的 L1 失效）。真实 kernel 里把所有等待从 cluster 降到 cta，整核 +0.2% / +0.4%，在噪声内。

## 陷阱
- 作用域不改变数值，探针查不出「该用 cluster 却用了 cta」：上游把跨 CTA 普通发布路径降成 `.acquire.cta` 3 次都数值正确，但这不说明合法；表里后两行按 PTX 内存模型保留 cluster（未认证）。
- 本 CTA 内的 arrive 不要写 `.release.cluster`，它会落成 `MEMBAR.ALL.CTA` + `MEMBAR.ALL.GPU` + `ERRBAR` + `CGAERRBAR`。
- 远程 arrive 只测过 `.release.cluster` + `.shared::cluster` 地址这一种写法，降级写法未测。
- 短 kernel 里一次性的 `barrier.cluster.arrive.release` / `wait.acquire`、`fence.acq_rel.cluster` 也带 `CCTL.IVALL` / `MEMBAR.ALL.GPU`，不要默认忽略（上游约 20 µs 的整核把首尾 cluster barrier 的 arrive 从 `.release` 改 `.relaxed` 快 3.3%，该写法的正确性未经探针认证）。

来源：ForgeKernel `hw_kb/cuda/sm100/mbarrier_wait_scope.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 6 条契约全部 PROBE PASS（cluster = 2 下三种 `try_wait` 写法的数值、SASS 足迹、两组计时，以及 arrive 的足迹）；普通跨 CTA 发布是否**必须**用 cluster 作用域、远程 arrive 的降级写法均未认证。
