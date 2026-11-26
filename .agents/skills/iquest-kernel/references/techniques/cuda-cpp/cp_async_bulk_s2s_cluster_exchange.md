<!-- tags: attention, gemm, reduction, any; symptoms: sync-stall, smem-conflict; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline, cluster; h20: untested -->
# cp_async_bulk_s2s_cluster_exchange：把一段 smem 用 bulk 异步拷贝整体搬进 cluster 内另一个 CTA 的 smem（对端 mbarrier 记账）

**适用** cluster 内 CTA 之间交换 KB 级的连续 smem 段，不想每线程发 `st.shared::cluster`（每条 8 B）再加一次 `barrier.cluster` 确认对端写完。
**SM90** 可用：`cp.async.bulk.shared::cluster.shared::cta`、`mapa`、远程 `mbarrier.arrive`、`st.async` 是 Hopper 起就有的；条目的片段在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编（只编译，出 `UBLKCP.S.S` / `SYNCS.ARRIVE.TRANS64.RED` / `STAS.64`）。条目的读数来自 sm_100。

## 症状
已经在写这条 PTX 而卡在：对端 barrier 永远不满（挂死）；用 `commit_group + wait_group.read` 保护源面仍然发出脏数据；不知道何时可以安全退出。

## 做法
`src` 是本 CTA 的 smem 地址；`dst` 和 `mbar` 都是**对端**地址（本地偏移经 `mapa.shared::cluster` 转换，两边 smem 布局相同）。两种记账形式，**不能混用**：

| | 形式 A（接收方 arm） | 形式 B（发送方 arm） |
|---|---|---|
| 接收 barrier | `init(1)`，接收方在 cluster 会合**之前** `arrive.expect_tx(将收到的总字节)` | `init(N)`（N = 发送方个数），接收方**什么都不 arm** |
| 发送方 | 会合后直接发拷贝 | 每个发送方给对端发一条远程 `mbarrier.arrive.expect_tx.shared::cluster.b64 _, [mp], tx`，tx = 它实际发给该对端的字节 |
| 何时用 | 接收方事先知道总字节 | 各发送方字节数不同 |

```cpp
__device__ __forceinline__ void bulk_s2s(uint32_t dst_local, uint32_t src, uint32_t nb, uint32_t mbar_local, uint32_t peer) {
  const uint32_t dp = mapa_u32(dst_local, peer), mp = mapa_u32(mbar_local, peer);   // dst and mbar both mapped to the peer, src not
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dp), "r"(src), "r"(nb), "r"(mp) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t cbar) {           // remote arrive: the destination operand must be the sink _
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(cbar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx_remote(uint32_t cbar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;" :: "r"(cbar), "r"(tx) : "memory");
}

// ---- Form A: pairwise exchange, the same source face reused for two rounds (cluster 8, peer = rank ^ 4)
if (tid == 0) {
  mbar_init(data1, 1); mbar_init(data2, 1); mbar_init(ack, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  mbar_arrive_expect_tx(data1, NB); mbar_arrive_expect_tx(data2, NB);   // arm before the rendezvous
}
/* ... write source face sSrc ... */
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");             // generic writes -> visible to the copy engine
__syncthreads();
cluster_sync();                                                          // the kernel's only cluster rendezvous
if (tid == 0) bulk_s2s(sR1, sSrc, NB, data1, peer);
while (!mbar_try_wait(data1, 0)) {}             // the peer's round 1 has fully arrived => the peer's source face has been read
if (tid == 0) mbar_arrive_remote(mapa_u32(ack, peer));                   // tell the peer
while (!mbar_try_wait(ack, 0)) {}               // wait for the peer to tell me the same: only then may the source face be rewritten
/* ... rewrite sSrc; fence.proxy.async.shared::cta; __syncthreads ... */
if (tid == 0) bulk_s2s(sR2, sSrc, NB, data2, peer);
while (!mbar_try_wait(data2, 0)) {}

// ---- Form B: all-to-all, receive barrier init(CSZ), the receiver does not arm
if (tid == 0) { mbar_init(rbar, CSZ); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
/* receive face ready before the rendezvous (sentinel prefill) */ __syncthreads(); cluster_sync();
const uint32_t tx = 8 + (has_payload ? SLOT_B : 0);                      // the bytes I actually send to this peer
if (lane == 0) for (int h = warp; h < CSZ; h += NWARP) {
  mbar_arrive_expect_tx_remote(mapa_u32(rbar, h), tx);                   // arrive + expect_tx in one instruction
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
               :: "r"(mapa_u32(tag + rank * 8, h)), "r"(a), "r"(b), "r"(mapa_u32(rbar, h)) : "memory");
  if (has_payload) bulk_s2s(recv + rank * SLOT_B, src + h * SLOT_B, SLOT_B, rbar, h);
}
while (!mbar_try_wait(rbar, 0)) {}              // flip => all bytes of the CSZ senders have landed
```
`mapa_u32` 见 `cluster_xchg_transport_ladder`；`mbar_init` / `mbar_arrive_expect_tx` / `mbar_try_wait` / `cluster_sync`（`barrier.cluster.arrive.release` + `wait.acquire`）条目未给出定义。退出条件（形式 A）：我等的每个数据 barrier 都翻转了（没人还在写我）+ ack 到了（没人还在读我），不需要第二次 cluster 会合。

## 判据
SASS：s2s 拷贝是 `UBLKCP.S.S`，远程 `arrive.expect_tx` 是 `SYNCS.ARRIVE.TRANS64.RED`，`st.async` 是 `STAS.64`。

## 上游数字
没有计时认证：只认证记账机制和字节正确性。探针：cluster 8、64 个 CTA；形式 A 每轮两段 16 KB + 128 B；形式 B 每个发送方给每个对端 8 B 小头 + 可选 2048 B 负载，五种负载模式都 64/64 翻转。负对照：不加任何保护直接重写源面，对端第 1 轮数据是脏的（max_diff 63997）。

## 陷阱
1. `cp.async.bulk.commit_group` + `wait_group.read 0` **不保护** mbarrier 完成机制的拷贝（它只收集 `.bulk_group` 完成机制的拷贝）；探针里这样写读到干净数据只能算时序巧合。认证过的排空方式是成对 ack：接收方等自己的数据 barrier 翻转后，给发送方的 ack barrier 发一条远程 arrive。
2. 形式 B 里接收方绝不能再 arm：探针里接收方多做一次本地 `expect_tx`，64 个 CTA 全部 `flipped = 0`（挂死，不是错数）。
3. 形式 A 的 arm、接收面和 barrier 的就绪都必须在 cluster 会合之前；源面若刚被普通 `st.shared` 写过，拷贝前要 `fence.proxy.async.shared::cta` + `__syncthreads()`。
4. 远程 `arrive` / `arrive.expect_tx` 的目的操作数必须是 `_`；`st.async` 的目的地址和 barrier 必须在同一个（目的）CTA，都经 `mapa`。

来源：ForgeKernel `hw_kb/cuda/sm100/cp_async_bulk_s2s_cluster_exchange.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（两次独立运行都通过，探针未随发布附带）；只认证记账机制和字节正确性，不认证性能。
