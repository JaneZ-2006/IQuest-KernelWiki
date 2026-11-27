<!-- tags: gemm, attention; symptoms: sync-stall, load-sink; sm90: partial; evidence: neutral; bound: memory, compute; role: diagnostic; needs: tensor-core; h20: untested -->
# tmem_ld_epilogue_issue_order：分块 epilogue 里「读回 / 转换 / `st.shared` / `fence.proxy.async` / 会合 / TMA store」的硬顺序边，以及源码重排在 SASS 里到底留下什么

**适用** 分块 epilogue：寄存器结果 → 转换 → 写 smem 暂存槽 → 一个线程用 TMA store（`cp.async.bulk.tensor` S2G）写回 gmem，槽循环复用。
**SM90** 仅部分可用：步骤 ④–⑧（`st.shared` / `stmatrix`、`fence.proxy.async.shared::cta`、`bar.sync`、TMA store、`cp.async.bulk.commit_group` / `wait_group.read`）和依赖链测量法不依赖 Blackwell；步骤 ①②（`tcgen05.ld` / `tcgen05.wait::ld`，SASS `LDTM`）及全部周期读数是 sm_100 TMEM 专有，sm_90 上不适用，SASS 行为需重读。

## 症状

- 打算做「跨块轮转 / 写槽与转换交错 / 把会合换成 mbarrier」，或时间线上每个 epilogue 块周期里的 wrap 比会合等待还长。
- TMA store 写出陈旧字节（静默错误）：`fence.proxy.async` 位置不对或槽复用过早。

## 做法

一个 epilogue 块的硬顺序边（④ 起对 sm_90 适用）：

| 步骤 | 指令 | 必须在其后 | 它挡住什么 |
|---|---|---|---|
| ③ 转换 | `cvt.rn.bf16x2.f32` 等 | 数据就绪 | — |
| ④ 写槽 | `st.shared` / `stmatrix` | ③；且该槽上一轮的 TMA store 已读完（⑧） | — |
| ⑤ 跨 proxy | `fence.proxy.async.shared::cta` | 本线程本块**最后一次** ④ | ⑥ |
| ⑥ 会合 | `bar.sync id, N`（或 mbarrier） | ⑤ | ⑦ |
| ⑦ 发 store | `cp.async.bulk.tensor` S2G + `cp.async.bulk.commit_group`（一个线程） | ⑥ | — |
| ⑧ 还槽 | `cp.async.bulk.wait_group.read N`（只在发 store 的线程上） | ⑦ | 下一次写该槽的 ④（经一次 ⑥ 传给其它线程） |

槽复用的安全条件（由 bulk-group 语义推出）：发 store 的线程在第 c 块之后、第 c+1 块会合之前执行 `wait_group.read N`；S 个槽时要求 **`N ≤ S − 2`**。

源码重排的效果（条目的 sm_100 SASS 读数）：
- `fence.proxy.async.shared::cta` 在 SASS 里是两条：`MEMBAR` + `FENCE.VIEW.ASYNC.S`。
- 两次会合之间的源码重排往往不改变 SASS；可靠地改变 SASS 的是「把指令挪过一次会合」「改变会合次数」「去掉切断基本块的东西」（除法慢路径、分支）。

测「发出 → 数据可用」延迟要用**依赖链法**：让第 i 次读的地址依赖第 i−1 次读回的数据（加一个编译器证明不了为 0 的量），循环 256 次的时间 / 256。条目的写法（读回指令是 TMEM 的，sm_90 上换成你要测的 load）：

```cpp
uint32_t z = 0, acc = 0;
const unsigned long long t0 = clk();
#pragma unroll 1
for (int it = 0; it < 256; ++it) {
  uint32_t v[32];
  tm_ld32x32b_x32(tbase + ((uint32_t)(32 * warp) << 16) + z, v);   // the address depends on the previous round's data
  /* X: st.shared / fence.proxy.async.shared::cta / bar.sync 1, 128 */
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
  acc += v[it & 31];
  z = (v[0] == 0xDEADBEEFu) ? 1u : 0u;                              // the payload is small integers: always 0, unknown to the compiler
}
const unsigned long long per_readout = (clk() - t0) / 256;
```

## 判据

`cuobjdump -sass` 数会合（`BAR`）次数和每块的 `MEMBAR` + `FENCE.VIEW.ASYNC.S` 对数（每线程每块一次）；重排前后逐条对比关键指令序列，序列相同说明重排是空操作。验收数据的 payload 必须编码坐标，常数 payload 暴露不了提前读 / 陈旧读。

## 上游数字

sm_100 probe（128 线程、1 CTA、3 次取最好），在 `tcgen05.ld` 与 `wait::ld` 之间插入 X 时每次依赖读回的周期数：无 168；一条 `st.shared.v4` 166；`bar.sync 1, 128` 184；`fence.proxy.async.shared::cta` 192；三者都有 199。即 `bar.sync` / fence 各只加 16 / 24 周期。**收益没有认证，没有整 kernel 读数**；这些数字是 TMEM 读回的，不能搬到 sm_90。

## 陷阱

1. `fence.proxy.async` 每线程每块一次，放在本块最后一次写之后、会合之前；插在几段写之间只覆盖它之前的写（TMA 读到陈旧字节，静默错误）。
2. `wait_group` 只在发 store 的线程上执行——bulk-group 记账是每线程的；其它线程靠下一次会合继承槽的安全性。
3. `%clock64` 打点陷阱：读时钟没有数据依赖，ptxas 可能把它排到 scoreboard 等待之前，「load 后读一次、wait 后读一次」测不出延迟（差值只有几个周期）。
4. （sm_100）不要省掉每块的 `wait::ld`，它等的是本线程此前发出的**全部** `tcgen05.ld`。

来源：ForgeKernel `hw_kb/cuda/sm100/tmem_ld_epilogue_issue_order.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 重新认证（`PROBE PASS`，cell `chain` / `order` + SASS 顺序统计，probe 未随发布包提供）；收益未认证，没有整 kernel 读数；未在 sm_90 上认证。
