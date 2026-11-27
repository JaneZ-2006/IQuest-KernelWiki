<!-- tags: attention, gemm, gather-select; symptoms: sync-stall; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# mbarrier_wait_encoding：mbarrier 等待的两种编码——挂起式等待 ↔ 非阻塞 try/test + 显式自旋

**适用** mbarrier 流水已经建好、等待目标也对，但热路径上每趟都要经过一次等待（warp 专门化的 producer/consumer 主循环）。只管**怎么编码等待**，不管流水怎么搭。
**SM90** 可用：`mbarrier.try_wait*` / `mbarrier.test_wait*` 是 sm_90 的 PTX 指令。

## 症状
- SASS：循环体内有 `NANOSLEEP.SYNCS`，回溯正是 `producer_acquire` / `consumer_wait`（或 `cute.arch.mbarrier_wait`）的调用点。
- 结构上没别的可解释：不是 `BAR.SYNC` 密集（那是原语选错，见 `handoff_sync_choice`），也不是取数与地址运算逐条交错（见 `gather_index_prefetch`）。
- 反触发：等待很少真的发生（producer 领先够多、stage 够深）时两种编码无可测差别；SM 上并发 warp 多时自旋可能**更慢**。

## 做法
| | 挂起式（默认） | 非阻塞 + 显式自旋 |
|---|---|---|
| pipeline | `consumer_wait(state)` / `producer_acquire(state)` | `consumer_try_wait(state)` / `producer_try_acquire(state)` |
| arch | `cute.arch.mbarrier_wait(bar, phase)` | `cute.arch.mbarrier_try_wait` / `mbarrier_test_wait` |
| 未满足时 | 挂起 warp（硬编码 suspendTimeHint `10_000_000`），每次等待付一次唤醒延迟 | 返回 `false`，warp 驻留，循环自己写 |

`test_wait` 是纯查询（从不挂起），`try_wait` 允许实现短暂挂起。从改动最小到最大：

```python
# (a) token 形式：先试一次，失败才回落到挂起等待
tok = pipe.consumer_try_wait(cstate)
pipe.consumer_wait(cstate, tok)     # token true -> the internal if_generate skips the blocking wait

# (b) consumer 侧紧自旋（consumer_wait 可整个去掉）
tok = pipe.consumer_try_wait(cstate)
while tok == 0:
    tok = pipe.consumer_try_wait(cstate)

# (c) producer 侧紧自旋：token 必须交回
tok = pipe.producer_try_acquire(pstate)
while tok == 0:
    tok = pipe.producer_try_acquire(pstate)
pipe.producer_acquire(pstate, tok)   # wait skipped; the expect_tx arrive still happens

# (e) 手工分配的 barrier：替换 cute.arch.mbarrier_wait(bar, phase)
@cute.jit
def bar_wait_spin(bar, phase):
    ok = cute.arch.mbarrier_try_wait(bar, phase)   # try family: allows a brief hardware suspension, no hint
    while ok == 0:
        ok = cute.arch.mbarrier_try_wait(bar, phase)
```

条目给的内联 PTX 是 `mbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2;` + `selp.b32 $0, 1, 0, p;`，要求 `has_side_effects=True` **且** `~{memory}` clobber。CUDA C++ 对应物（不是条目原文；nvcc 12.8 `-arch=sm_90a` 编译验证，SASS 为 `SYNCS.PHASECHK.TRANS64.TRYWAIT`、无 `NANOSLEEP`）：

```cpp
__device__ __forceinline__ uint32_t mbar_try_wait(uint32_t bar_smem_addr, uint32_t phase) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.b32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"(bar_smem_addr), "r"(phase) : "memory");
    return ok;
}
// bar_smem_addr = (uint32_t)__cvta_generic_to_shared(&bar);
while (mbar_try_wait(addr, phase) == 0) { }
```

## 判据
- PTX：阻塞面只出 `mbarrier.try_wait*`，`mbarrier_test_wait` 只出 `mbarrier.test_wait*`（两族互斥）；不要用操作数个数做判据。
- SASS：只有阻塞面留下 `NANOSLEEP`；循环体内 `NANOSLEEP` 应为 0。token 形式 (a) 的跳过是运行期分支，静态 `NANOSLEEP` 计数**不会**归零，只能用计时验收。
- 正确性契约：同一输入在一个进程里连续 launch N 次（N=12 足够），确定性输出逐位相同——自旋写错的三种失败里有一种是数据竞争，单次 launch 可能侥幸通过。

## 上游数字
- 微基准（132 CTA × 64 线程，2-stage ring，8192 次握手）：挂起式在中位数和最小值上都更慢（只认证方向）。
- KEEP：9 个等待点全换成 (e)，1 CTA/SM × 12 warp，gate 2.0927 → 2.0757 ms（−0.81%，与另一改动捆绑不可分离），`stall_mio` 0.23 → 0.52（自旋的 smem barrier 读）。
- 第二次落地：13 个等待点，gate −0.72%，捆绑读数，在噪声带内。
- 循环体两个 full 等待点换成 (e)：进程内配对 e2e 比值 1.0184（低于该探针自己的 1.02 线，记为 FAIL）；落地树上（等待已被提前轮询挪出热路径）同作业比值 +0.07%，持平。
- 条目未写明 GPU 型号。

## 陷阱
1. `producer_get_barrier(state)` 返回 **full** barrier（consumer 该等的），`consumer_get_barrier(state)` 返回 **empty** barrier（producer 该等的）；搞反 = 死锁或提前放行。
2. producer 侧不能把 `producer_acquire` 整个删掉：`PipelineTmaAsync` 里它还负责 full barrier 上的 `arrive_and_expect_tx`，不调用 = 死锁。只动等待一侧，arrive / expect_tx 的计数不要改。
3. phase 直接抄调用方自己的 `state.phase`（Producer 初始 1，Consumer 初始 0）；自己维护副本是 off-by-one 的主要来源，表现为死锁或读到旧 stage。
4. 自旋不是免费的（占发射槽、每次重试一次 smem barrier 读），必须同作业 A/B；`while tok == 0:` 要在 `@cute.kernel` 体内或自带 `@cute.jit` 的 helper 里。一次把全部 12 个等待点改成自旋的变体编译失败（`TYPE_UNSTABLE_JOIN`），条目只认证了循环体内的站点。

来源：ForgeKernel `hw_kb/cutedsl/sm90/mbarrier_wait_encoding.md`（Apache-2.0）。条目的认证状态：GPU 探针认证（同作业三变体 A/B/C，六项契约，探针未随发布）+ ✅ KEEP-certified；「去掉 `~{memory}` 会永远自旋」标为 `[INFERRED]`、对照变体未跑；条目未注明 DSL 版本。
