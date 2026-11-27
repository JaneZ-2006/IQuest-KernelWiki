<!-- tags: attention, gemm, gather-select; symptoms: sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# handoff_sync_choice：producer→consumer 的流式供给用 mbarrier 逐 stage 流水，全员会合的 NamedBarrier 只留给一次性交接

**适用** warp 专门化 kernel 里 producer 一 stage 一 stage 搬运 KV/操作数流、consumer 逐 stage 消费；要决定交接用 `barrier.sync`（具名 barrier 全员到齐）还是 `mbarrier`。
**SM90** 可用：`barrier{.cta}.sync` 与 `mbarrier.arrive` / `mbarrier.try_wait` 都是 sm_90 的 PTX 指令。

## 症状
- SASS：主循环区域（以 MMA 包络为界）里 `BAR.SYNC` 密集（量级约为每趟 × 每个交接点），而 mbarrier 形式的 `SYNCS.PHASECHK` / `DEPBAR` 不出现 → 交接是全员会合。
- 条目的 NCU 三联征（我们拿不到）：`tensor_pct` 低 + `dram_pct` 低 + `stall_barrier` 高，三项要一起读——双方互等时算力和带宽**同时**闲置。

## 做法
| | NamedBarrier 全员会合 | mbarrier 逐 stage 流水 |
|---|---|---|
| 语义 | **双方**线程都到才放行 | phase 翻转，一方 arrive / 一方 wait |
| 供给延迟 | **串进关键路径**：producer 等 consumer 算完才敢覆写，consumer 等 producer 搬完才能算 | producer 领先 N 个 stage，传输延迟藏在 consumer 的计算后面 |
| 正当用途 | 一次性 / 低频交接（每 kernel 常数次会合、epilogue 汇合点） | 流式供给（默认选择） |

条目不重复代码，指向两条已认证路径：mbarrier 三件套（TMA G2S → `PipelineTmaAsync` → WGMMA SS，见其 `wgmma_tma_mbarrier`）和运行期切子环的每 WG 独立流水（`pipeline_runtime_subring`）。DSL 公开 API：`cutlass.pipeline.PipelineTmaAsync`（producer_acquire / consumer_wait / consumer_release）、`cutlass.pipeline.NamedBarrier`（`arrive_and_wait`）。

附带规则：交接面上「会合 + 出口读-改-写」是必须一起删的一对——若 consumer 能直接消费未修改的面、把那一步并进自己的操作数形成，则 RMW 去掉后会合也没有存在理由；每线程 `fence_view_async_shared()` + mbarrier full arrive（count = 全部生产线程）已携带同样且更强的次序。

## 判据
- 主循环区域的 `BAR.SYNC` 条数下降，出现 `SYNCS.PHASECHK` / `DEPBAR`。
- 诊断窗口只取主循环；prologue / epilogue 的一次性会合不算。

## 上游数字
- 把流式供给做成会合的一个实测 kernel（内部普查探针）：主循环区 `BAR.SYNC`×38，`tensor_pct` 15%，`stall_barrier` 16%，`dram_pct` 9%，端到端比健康形式差数倍（条目未给具体倍数）。
- 删掉一对「会合 + RMW」：每 chunk 段间会合 5 → 4，gate 0.435 → 0.4173 ms（−4.07%，与下游改 fp16 操作数捆绑，不可分离）。
- 给两个 ping-pong consumer WG 多加一对 NamedBarrier 槽来「错开」elementwise 段：gate 0.21361 → 0.2189 ms（+2.48%，变慢），去掉后 0.21381 ms。
- 条目未写明这些数字的 GPU 型号。

## 陷阱
1. 不要矫枉过正：每 kernel 常数次的一次性交接（单次大 TMA load、epilogue 会合）用 NamedBarrier 完全正当，为它建流水是纯复杂度税。判据是**频率 × 是否在稳态供给路径上**。
2. 只凭 barrier stall 高不能定罪：算法本身会合点密集的 kernel 也有；要加上「会合原语出现在稳态供给路径」的 SASS 形状判据。
3. 会合只有在双方**真的会相撞**时才买到东西；「一方的串行段比另一方的在途窗口长」不等于相撞，加会合前要有相位重叠的读数。

来源：ForgeKernel `hw_kb/cutedsl/sm90/handoff_sync_choice.md`（Apache-2.0）。条目的认证状态：这是一条读数/选型配方；判据来自 GPU 实测（内部探针，两轮 SASS 普查 + NCU），陷阱里的两组读数为 ✅ KEEP-certified（评测作业号未记录）；条目未注明 DSL 版本。
