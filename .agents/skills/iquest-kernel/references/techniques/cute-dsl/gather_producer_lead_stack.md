<!-- tags: gather-select, attention; symptoms: sync-stall, load-sink; sm90: yes; evidence: gain; bound: memory, compute; role: technique; needs: none; h20: untested -->
# gather_producer_lead_stack：gather producer 的两个杠杆叠加——lane 持下标 × 按 stage 逐个等 empty，实测超加性

**适用** warp 专门化的 gather 型 producer（稀疏注意力 top-k KV、MoE 路由）比 consumer 慢，consumer 在 mbarrier 上自旋；smem 已到上限、ring 不能再加深。
**SM90** 可用：用到 `mbarrier`、`cp.async` 与 `shfl.sync.idx`，条目在 H100 上认证。

## 症状
- producer 的 empty 等待在每趟顶部成组出现：SASS 里第一条 `LDGSTS` 之前有 N 条连续的 `SYNCS.PHASECHK`（`SSSS…LDGSTS`）。
- consumer 的 empty-arrive 位于两个不同深度（`wait_group(1)` 之后一次、`wait_group(0)` 之后一次）——说明有 stage 早已空出却没人填。
- 条目的角色暴露账本里 `spin` 占比远高于参考且 `long_scoreboard` 主导（我们拿不到该账本）。

## 做法
两个互相独立的杠杆：
1. **下标往返**挡在每次 copy 前 → 见 `gather_index_lane_owned`（每 lane 一个下标，`shfl.sync.idx` 广播）。
2. **ring 的 acquire 粒度**：一趟深的 ring 若在趟顶 `for st: wait(empty[st])` 等所有 stage 都空，最早释放的 stage 会空闲一整个 gather 往返。改成只等正在填的那一段，零成本的时序改动：

```python
# producer trip loop. Baseline form: wait for all stages to be empty at the top of the trip
#   if t > 0:
#       for st in range_constexpr(NSTAGE): mbarrier_wait(mbar + EMPTY + st, (t-1) & 1)
#   for si in range_constexpr(NSTAGE): st = FILL_ORDER[si]; ...fill st...
# Changed to: wait for the segment being filled
for si in cutlass.range_constexpr(NSTAGE):
    st = FILL_ORDER[si]
    if t > 0:
        cute.arch.mbarrier_wait(mbar + (MBAR_EMPTY + st), (t - 1) & 1)   # only THIS stage
    ...fill stage st (indices per gather_index_lane_owned)...
    cute.arch.cp_async_mbarrier_arrive_noinc(mbar + (MBAR_FULL + st))
```

条目没有给 CUDA C++ 写法；用到的公开接口是 `cutlass.cute.arch.mbarrier_wait`、`cp_async_mbarrier_arrive_noinc`。

## 判据
- SASS：`SYNCS.PHASECHK` 不再在趟顶成组，而是分散在各 stage 的填充段之前；`HGMMA`、`LDGSTS` 条数不变（只改 producer）。
- 「去掉一个 ≈ −加上一个」（条目两者都对称到 0.6 pp 以内）才算独立杠杆；要同时测「全开」和「去一」。

## 上游数字
H100、cutlass-dsl 4.6.1，gather-attention 认证树，六变体 × 三轮同作业，device ms 抖动 < 0.03%：

| 变体 | device ms | vs_ref | spin 暴露 ns |
|---|---|---|---|
| base | 3.4056 | 0.604 | 1,126,670 |
| +lane_index | 3.2279 | 0.638 | 990,781 |
| +ring_per_stage | 3.1314 | 0.660 | 879,610 |
| all | 2.9866 | 0.702 | 800,845 |

单加 lane_index +5.48%、ring_per_stage +9.23%；全开 +16.16%，大于单加之和 +14.71%（耦合 +1.46 pp）。`LDL/STL`：base 20/20，+ring 25/25，+lane 12/12。把 FILL_ORDER 改成 consumer 的释放顺序没有额外收益（3.148 对 3.135 ms）。

## 陷阱
1. 趟顶一次等完所有 empty 看着「干净」，却让最早释放的 stage 空等一整个 gather 往返。
2. 按 stage 等会让多个 phase 分别保活，条目里多出 5 条 `LDL/STL`（20 → 25）。
3. 噪声地板要用自己 device ms 的重复离散度算，不要用同作业 ratio 的抖动（条目里后者三轮可达 3.8%，会把真实的 1–2% 判成无效）。
4. 上限：全开后仍剩 0.80 ms 自旋，是 gather **数据**本身的往返（每趟 64 条 LDGSTS 一次 DRAM 往返、ring 只有一趟深），要靠改几何或让 producer 领先超过一趟（需要 smem）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/gather_producer_lead_stack.md`（Apache-2.0）。条目的认证状态：✅ Verified，GPU 杠杆定价探针认证（H100，cutlass-dsl 4.6.1 镜像），`PRICE-OK levers=2 rounds=3`，六个版本正确性全过；探针未随发布。
