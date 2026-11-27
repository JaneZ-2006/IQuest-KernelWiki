<!-- tags: gather-select, attention, gemm; symptoms: sync-stall, load-sink; sm90: yes; evidence: mixed; bound: memory, compute; role: technique; needs: async-pipeline; h20: untested -->
# cp_async_mbarrier_ring：`cp.async` 落地后由硬件直接 arrive 到 mbarrier，生产者不阻塞、整个环深同时在途

**适用** 生产者线程用 `cp.async` 往多级 smem 环里供数、消费者线程逐级消费的 kernel（warp 专职化的 gather + 计算）。
**SM90** 可用：`cp.async.mbarrier.arrive.noinc` 与 mbarrier 都是 sm_90 指令；条目探针在 sm90 树下。

## 症状
- 源码形态：生产者主循环里「发本级」和「宣告本级已满」之间夹着 `cp_async_wait_group(0)` 或整 warpgroup 的会合（`NamedBarrier.arrive_and_wait()` / `__syncthreads()`）。SASS 里是 `LDGDEPBAR` + `DEPBAR`。
- 后果：任一时刻只有一级在途，每级都把整个 gmem 往返暴露在关键路径上。（条目的 NCU 三联：tensor 绝对忙时与参照相当但 `tensor_pct` 只有一半、`stall_long_sb` 高——我们拿不到。）

## 做法
`cp.async.mbarrier.arrive.noinc.shared::cta.b64 [mbar]` 的语义：本线程此前发出的所有 `cp.async` 落地后，替本线程在 `mbar` 上 arrive 一次；发射线程执行完立刻继续。

CuTe DSL 裸写法（条目原文）：
```python
# Init: the arrive count of full = number of producer threads that will arrive
if warp_idx == 0:
    for s in cutlass.range_constexpr(NSTAGE):
        cute.arch.mbarrier_init(bars + s,           NPROD)   # full[s]
        cute.arch.mbarrier_init(bars + NSTAGE + s,  NCONS)   # empty[s]
cute.arch.mbarrier_init_fence()
cute.arch.sync_threads()

# producer: wait for empty -> issue -> asynchronous arrive -> next round immediately
cute.arch.mbarrier_wait(bars + NSTAGE + p_st.index, p_st.phase)
issue_stage(..., p_st.index)
cute.arch.cp_async_mbarrier_arrive_noinc(bars + p_st.index)   # <<< this entry's recipe
p_st.advance()

# consumer: wait for full -> read -> plain arrive to release
cute.arch.mbarrier_wait(bars + c_st.index, c_st.phase)
consume_stage(..., c_st.index)
cute.arch.mbarrier_arrive(bars + NSTAGE + c_st.index)
c_st.advance()
```
封装写法：`pipeline.PipelineCpAsync.create(..., producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, NPROD), consumer_group=...)`，生产者 `producer_acquire` → 发射 → `producer_commit` → `advance()`。生产者循环里**没有** `commit_group` / `wait_group` / 会合。相位：生产者从 `phase=1` 起，消费者从 `phase=0` 起。

CUDA C++ 对应物（本页自拟，指令名取自条目；CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 得 `ARRIVES.LDGSTSBAR.64.ARVCNT`；mbarrier 的 init / try_wait 写法见 mbarrier 相关页）：
```cpp
__device__ __forceinline__ void cp_async_mbarrier_arrive_noinc(uint32_t mbar /* shared 窗口地址 */) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbar) : "memory");
}
```

## 判据
- PTX：`cp.async.mbarrier.arrive` ≥ 1，生产者侧 `cp.async.wait_group` / `wait_all` == 0。
- SASS：出现 arrive-on-LDGSTS 助记符族（按正则 `LDGSTSBAR` 或同时含 `ARRIVE` 与 `LDGSTS` 匹配，不要硬编码一个串）；阻塞形式则没有它而出现 `DEPBAR`。`LDGSTS`（拷贝）和 `LDGSTSBAR...`（arrive）分开数。

## 上游数字
认证探针（256 MB 源、运行时非单调可重复行号、4 级环、64 趟、1 CTA/SM）：契约 `t(DRAIN)/t(RAW) ≥ 1.05` 且 `t(DRAIN)/t(PIPE) ≥ 1.05` 通过，三个变体与 int32 参考逐位相等。反方向（3 级在途改回 `commit_group → wait_group(0) → fence → mbarrier_arrive`，深度 1）在「每组 gather 已是 16 × LDGSTS.128 满突发」的树上 10.2516 → 10.0912 ms（−1.56%），但与另一改动捆绑、不可拆分。

## 陷阱
- `.noinc` 不预增计数：`full[s]` 的 arrive count 必须等于会在其上 arrive 的**生产者线程数**。写成 1（照抄 TMA 管线）→ 第一个线程的拷贝落地就翻转，结果按线程块状错、不报错不死锁；写大了 → 死锁。
- 每个生产者线程都要 arrive，绝不能包在 `elect_one` / `if tidx == 0` 里。
- arrive 必须紧跟本级的拷贝、在下一级拷贝之前（它跟踪「此前所有」cp.async，顺序错了只是没有重叠，不会报错）；消费者要逐级 wait / release，一次等完所有级 = 前瞻深度归零。
- 在途深度按瓶颈选：供给延迟暴露 → 本条目（加深）；生产者突发打乱同 CTA 消费者 / L2 端口 → 深度 1 的 `wait_group(0)` 反而是节流器。消费者是 WGMMA 时是否仍需 `fence.proxy.async.shared::cta` 条目未验证（[UNVERIFIED-BOUNDARY]），保险做法是 arrive 前加上。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cp_async_mbarrier_ring.md`（Apache-2.0）。条目的认证状态：GPU 探针认证（RAW / PIPE / DRAIN 三变体，八项契约 C1-C8）；深度 1 节流的读数为捆绑 KEEP 评估，其解释标为推断（[INFERRED]）。
