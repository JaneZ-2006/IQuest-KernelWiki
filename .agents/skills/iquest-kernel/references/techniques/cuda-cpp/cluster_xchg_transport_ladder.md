<!-- tags: reduction, attention, any; symptoms: sync-stall, smem-conflict; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: cluster; h20: untested -->
# cluster_xchg_transport_ladder：cluster 内每个 CTA 交换一个 f32 的四种 DSMEM 传输写法、约束和 SASS 形态

**适用** 用 thread block cluster（CL ≤ 8，可移植上限）把「每 CTA 一个 f32」全交换成「每个线程都拿到 cluster 之和」，例如跨 CTA 的行归约、全局 max / sum。
**SM90** 可用：cluster、`mapa`、`ld/st.shared::cluster`、`st.async`、`barrier.cluster.*`、mbarrier 都是 Hopper 起就有的；条目的 SASS 序列和计时是在 sm_100 上读的，sm_90 上要重读。

## 症状
cluster 交换段的 SASS 里出现 `UCGABAR_ARV` / `UCGABAR_WAIT`、`MEMBAR.ALL.GPU`、`LD.E` / `ST.E`、`STAS`、`SYNCS.PHASECHK.TRANS64.TRYWAIT`，想知道各自来自哪条 PTX、或想换传输写法。

## 做法
| 写法 | 数据怎么走 | 完成信号 | 退出前 |
|---|---|---|---|
| push_mbar | 开头 `barrier.cluster.arrive.relaxed`，发送前 `barrier.cluster.wait`；CL 个线程各发 1 条 `st.async … mbarrier::complete_tx::bytes` | 本地 mbarrier（`expect_tx` = 本 CTA 将收到的字节数） | 无 |
| push_bar | 同上，但发 `st.shared::cluster.f32` | 第二次 `barrier.cluster.arrive.release` + `wait.acquire` | 无 |
| pull_all | 只写自己的槽；barrier 后每线程 CL 条 `ld.shared::cluster.f32` | 那一次 release / acquire | 读完 `arrive`，退出前 `wait` |
| pull_lane | 每线程 1 条 `ld.shared::cluster`（lane & 7 选对端），3 级 `__shfl_xor_sync` 合并 | 同 pull_all | 同 pull_all |

```cpp
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t r) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o; }
__device__ __forceinline__ float ld_cluster_f32(uint32_t a) {      // "memory" keeps it from being hoisted above the barrier
  float x; asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(x) : "r"(a) : "memory"); return x; }

// ---- pull_all (cluster 8)
__shared__ float slot0;
uint32_t pa[8];
for (int r = 0; r < 8; ++r) pa[r] = mapa_u32(smem_u32(&slot0), r);  // pure arithmetic, put it before any barrier
if (threadIdx.x == 0) slot0 = my_value;
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // one barrier: peer launched + peer's slot written
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
float s = 0.f;
for (int r = 0; r < 8; ++r) s += ld_cluster_f32(pa[r]);                  // the same summation order in every CTA
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // my remote reads are done
/* ... use s ... */
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");     // before exit: no peer is still reading me

// ---- push_mbar
__shared__ float slot[8]; __shared__ __align__(8) uint64_t bar;
if (threadIdx.x == 0) { mbar_init(smem_u32(&bar), 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  mbar_arrive_expect_tx(smem_u32(&bar), 8 * 4); }
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // only announces "I have launched", no membar
/* ... compute my_value ... */
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
if (threadIdx.x < 8)
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(mapa_u32(smem_u32(&slot[rank]), threadIdx.x)), "r"(__float_as_uint(my_value)),
                  "r"(mapa_u32(smem_u32(&bar), threadIdx.x)) : "memory");
while (!mbar_try_wait(smem_u32(&bar), 0)) {}
```
`smem_u32` / `mbar_init` / `mbar_arrive_expect_tx` / `mbar_try_wait` 是条目未给出定义的辅助函数（smem 地址转 u32、`mbarrier.init`、`mbarrier.arrive.expect_tx`、`mbarrier.try_wait.parity`）。公开 API 的同一机制是 `cooperative_groups::cluster_group::map_shared_rank`。

## 判据
SASS 对照（sm_100 上读的）：`arrive.relaxed` → 单独一条 `UCGABAR_ARV`；`arrive.release`（以及不写限定符）→ `MEMBAR.ALL.GPU` → `ERRBAR` → `CGAERRBAR` → `UCGABAR_ARV`；`wait.acquire` → `UCGABAR_WAIT` → `CCTL.IVALL` → `BRA` → `BAR.SYNC.DEFER_BLOCKING`（这条 `BAR.SYNC` 被前面的无条件 `BRA` 跳过）；`mapa` + `st.async` → `PRMT` + `STAS`；`st/ld.shared::cluster.f32` → 通用 `ST.E` / `LD.E`（不是 `STS` / `LDS`，延迟按通用访问算）。

## 上游数字
B200（sm_100）。四种写法之间**没有速度排名**。只有 arrive 限定符的读数：每线程在 arrive 前刚发出 8 条 `st.global` 时，arrive 本身的 `clock64` 周期（CTA 中位数）relaxed 41、不写限定符 856、`.release` 854；整次 launch 5.58 / 5.76 / 5.74 µs。在一个完整 kernel 里把 push_mbar 式握手的 arrive 从不写限定符改成 `.relaxed`：快 1.65%（三个负载 +2.02 / +2.08 / +0.84%，噪声 0.54 / 0.69 / 1.1%，第三个在噪声内）。

## 陷阱
1. 对端 smem 只在对端已启动且未退出期间可访问：push 写法发送前必须 `barrier.cluster.wait`；pull 写法退出前还要再过一次 barrier（读完 arrive、退出前 wait）。
2. **不写限定符就是 release**；pull 写法的数据 barrier 必须是 release / acquire，`.relaxed` 不发布对端写自己槽的那次 store。只有「仅宣告已启动」的早期 arrive 才用 `.relaxed`。
3. 远程读的 asm 要 `volatile` 且带 `"memory"` clobber，否则编译器可能把读提到 barrier 之前；每个 CTA 用相同的求和顺序 / shuffle 组合，结果才逐位一致。
4. 不用 mbarrier 的「值 + epoch 放一个 8 字节字、接收方轮询」写法在探针上是 `PROBE FAIL`（每次 launch 有 144–288 个线程在 2²² 次轮询内看不全 epoch，原因未找到；smem 在 launch 之间不清零），不要用。

来源：ForgeKernel `hw_kb/cuda/sm100/cluster_xchg_transport_ladder.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS max_diff=0`（四种写法，两次独立运行都通过，探针未随发布附带）；只记录写法、约束和 SASS 形态，不给传输方式间的速度排名。
