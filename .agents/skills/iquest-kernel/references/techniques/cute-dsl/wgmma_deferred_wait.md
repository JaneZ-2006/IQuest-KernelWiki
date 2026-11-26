<!-- tags: gemm, attention; symptoms: sync-stall; sm90: sm_90a; evidence: mixed; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# wgmma_deferred_wait：WGMMA 的 commit/wait 阶梯，把逐元素段藏进还在飞的 GEMM 里

**适用** 主循环是 GEMM → 逐元素 → GEMM → … 的链（attention 的 QK → softmax → PV 等），每个 GEMM 后面都紧跟 `wait_group(0)`。
**SM90** 需 sm_90a：`wgmma.fence` / `wgmma.commit_group` / `wgmma.wait_group` 是 SM90 WGMMA 的异步完成模型。

## 症状
- SASS：每条链末尾都是 `WARPGROUP.DEPBAR.LE gsb0, 0x0`（全部排空），直方图里没有 `LE 0x1`；spill 为 0、其它都健康，只是张量核占空比低。
- 机制：WGMMA 发出后不阻塞；`commit_group` 把此前未提交的 wgmma 打成一组，`wait_group(N)` 等到「在飞 ≤ N 组」。

## 做法
每个调用点的规范发射形式：

```python
@cute.jit
def wg_gemm(tiled_mma, acc, tA, tB, wg_wait: cutlass.Constexpr[int],
            zero_init: cutlass.Constexpr[bool] = True):
    warpgroup.fence()                       # must fence after generic code has touched acc
    mma_atom = cute.make_mma_atom(tiled_mma.op)   # new atom per call site
    mma_atom.set(warpgroup.Field.ACCUMULATE, not zero_init)  # first k-block overwrites instead of zeroing
    for kb in cutlass.range_constexpr(cute.size(tA, mode=[2])):
        cute.gemm(mma_atom, acc, tA[(None, None, kb)], tB[(None, None, kb)], acc)
        mma_atom.set(warpgroup.Field.ACCUMULATE, True)
    warpgroup.commit_group()                # previously uncommitted wgmmas = one group
    if cutlass.const_expr(wg_wait >= 0):
        warpgroup.wait_group(wg_wait)       # wait until <= wg_wait groups are in flight
```

阶梯（两个 GEMM + 一段逐元素）：

```python
wg_gemm(tiled_mma, acc1, tA1, tB1, wg_wait=-1)   # G1: in flight after issue
wg_gemm(tiled_mma, acc2, tA2, tB2, wg_wait=1)    # reaps only G1; G2 stays in flight
for i in cutlass.range_constexpr(cute.size(acc1)):
    out_frag[i] = f(acc1[i])                # acc1 retired; acc2 in flight and must not be touched
warpgroup.wait_group(0)                     # reap G2; only then may acc2 be touched
consume(acc2)
```

逐元素结果要经 smem 喂给下一条 WGMMA 时，用 async-proxy fence + barrier，不要用 `wait_group(0)` 顺便同步（它排空整条流水）：

```python
copy_r2s(frag_f16, s_operand)
cute.arch.fence_proxy(cute.arch.ProxyKind.async_shared,
                      space=cute.arch.SharedSpace.shared_cta)
bar.arrive_and_wait()
wg_gemm(tiled_mma2, acc3, t_operand, tB3, wg_wait=1)
```

两条数据无关的链可并成一个 commit 组（一个 `fence` → 链 1 → 链 2 → 一个 `commit_group()` → 一个 `wait_group(0)`），前提三条全满足：A 是同一组只读寄存器、B 是不同的 smem descriptor、累加器不同；两链之间**不**加第二个 fence。

## 判据
- 单旋钮 wait-flip A/B：同一 kernel 只改 G2 调用点那一个参数（`wait_group(1)` 对 `wait_group(0)`），延迟版必须明显更快（探针阈值 `serial / overlap ≥ 1.05`）。
- SASS：逐元素段的 FFMA / 转换指令块必须位于**最后一条 HGMMA 之后、收割它的等待之前**；若被 ptxas 沉到等待之后，重叠没有成立。
- `WARPGROUP.DEPBAR.LE <n>` 立即数直方图按循环区域读：开一级阶梯恰好多一个 `LE 0x1`、少一个 `LE 0x0`；N 步全展开的深度 1 阶梯读作 `{LE 0x0 x1, LE 0x1 x(N−1)}`。这只证明等待深度进了 cubin，不证明藏住了东西。

## 上游数字
- 探针（GPU 认证）：wait-flip A/B 实测 1.101 / 1.103 / 1.104（三次重跑），数值 `max_diff=0.0`。
- 生产 kernel 的 KEEP 读数：后一 GEMM 依赖前一累加器、挪进窗口的段以阻塞式 mbarrier 等待开头时 0.5016 → 0.5062 ms（**慢 0.92%**）；两条互相独立的链、窗口内无阻塞等待时 0.9362 → 0.9365 ms（中性）；合并 commit 组 0.4459 → 0.435 ms（−2.44%）；全角色合并 + 一个 N=4 阶梯 0.7528 → 0.7478 ms（跨作业读数，在噪声带内）。硬件型号条目未写。

## 陷阱
- `wait_group` 数的是组不是 GEMM：想单独收割的 GEMM 必须有自己的 `commit_group`；`wait_group(1)` 必须在第二个 GEMM 提交**之后**，否则条件已满足、不等待，读 acc1 是竞争。
- 重叠段的操作数必须与**所有**在飞累加器严格不相交（包括经 reshape 视图的读、f32→f16 转换、store），否则数值 UB 或被静默串行化。
- 在飞窗口里的逐元素段要是「中等大小的直线代码」：4096 条全展开 FFMA（≈64KB SASS）使比值从 1.114 塌到 0.998；运行时次数的内层循环使比值为 1.020（被静默串行化）。实测安全：全展开 ≤ ~2K 条指令。
- 条目称「主循环自身回边带着在飞组滚动是安全的（实测 1.114）」；同目录的 `wgmma_backedge_pending_group` 给出了真实主循环里因此整函数串行化的读数，跨回边前按那一页逐 cubin 验收。

来源：ForgeKernel `hw_kb/cutedsl/sm90/wgmma_deferred_wait.md`（Apache-2.0）。条目的认证状态：GPU 探针认证（数值契约 + 单旋钮 wait-flip 因果契约）；生产 cubin 的 `commit` 轴足迹为 KEEP 认证，且明确是「足迹认证，不是定价」；乒乓窗口内 full wait 位置一条只有读数、待核对。条目未写 DSL 版本。
