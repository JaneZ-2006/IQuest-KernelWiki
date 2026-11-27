<!-- tags: any, launch; symptoms: sync-stall; sm90: yes; evidence: static; bound: overhead, compute; role: technique; needs: none; h20: untested -->
# elect_one：每个 warp 恰好选一个线程去发「只能单线程发」的指令（PTX `elect.sync`）

**适用** 用到 mbarrier / 裸 PTX `cp.async.bulk` 的 kernel：`mbarrier.init`、`mbarrier.expect_tx`、`mbarrier.arrive.expect_tx`、裸 `cp.async.bulk` 族只能由单线程发射。
**SM90** 可用：`elect.sync` 是 sm_90 指令（DSL 里 `check_arch(>= sm_90)`）。

## 症状
- 某个计数 / 约化结果**正好是正确值的 32 倍**（没选举），或 4 倍（128 线程 warpgroup 里只写了 elect、没包 warp 谓词），或 mbarrier 永远等不到：本该单线程发的指令被整个 warp 发了。不报错，静默算错。
- DSL：`AttributeError: module 'cutlass.cute.arch' has no attribute 'elect_one_sync'`——那是 CUTLASS C++ 的名字（`cutlass::arch::elect_one_sync()`，返回 bool 谓词），Python DSL 里只有 `with cute.arch.elect_one():`。

## 做法
CuTe DSL（条目原文）：
```python
# 整个 CTA 只要一个线程：外层 warp 谓词 + 内层 elect_one
warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
if warp_idx == 0:                      # the outer predicate must be warp-uniform
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar, NTHREADS)   # single-thread instruction
cute.arch.mbarrier_init_fence()   # called by everyone: makes the init visible to this CTA
cute.arch.sync_threads()          # a CTA sync is required between init and first use

cute.arch.mbarrier_arrive(mbar)
cute.arch.mbarrier_wait(mbar, 0)  # phase 0
```
CUTLASS C++ 写法（条目的对照表）：`if (elect_one_sync()) {...}`；mbarrier init 的 fence 是 `cutlass::arch::fence_barrier_init()`。

不依赖 CUTLASS 头文件的 CUDA C++ 对应物（本页自拟；CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 得 `ELECT`）：
```cpp
// 每个 warp 恰好选出一个线程（哪个 lane 不保证）；调用点必须整 warp 都在场
__device__ __forceinline__ bool elect_one_sync() {
    uint32_t pred = 0;
    asm volatile("{\n\t.reg .pred P_IN;\n\telect.sync _|P_IN, 0xffffffff;\n\tselp.u32 %0, 1, 0, P_IN;\n}"
                 : "=r"(pred) :: "memory");
    return pred != 0;
}
// if (threadIdx.x / 32 == 0 && elect_one_sync()) { mbarrier.init ... }
// 然后所有线程：fence.mbarrier_init.release.cluster; __syncthreads();
```

## 判据
条目用计数探针认证：128 线程（4 warp）下 `with elect_one():` 每 warp 选中数 == `[1,1,1,1]`；外包 `if warp_idx == 0:` 后 == `[1,0,0,0]`；无选举对照每 warp == 32。静态上：SASS 里出现 `ELECT`（该助记符为本页在 CUDA 12.8 sm_90a 编译读到，条目未给出）。

## 上游数字
没有计时认证。六个梯级全部 `PROBE PASS`（`max_diff=0.0`），只验证选中线程数、可见性和不死锁。

## 陷阱
- 作用域是 **warp** 不是 CTA：128 线程的 warpgroup 走到这里会有 4 个线程进入（「mbarrier 计数是 4 倍」的头号原因）。外层谓词必须 warp 一致（`warp_idx`、`tidx // 32`、`tidx < 64`），不能依赖 `tidx % 32` 或数据。
- 选中哪个 lane 不保证；需要特定 lane 就写普通谓词 `lane == 0`。DSL 里 region 内产生的值不能带出 region（编译期被拒）。
- 不要把每线程指令包进去：`cp.async`（非 bulk）、`cp.async.mbarrier.arrive` 每个线程都要发；`setmaxnreg` dec/inc 要整个 warpgroup 执行，包进去是死锁 / 未定义。DSL 的 TMA copy atom 内部已做 elect，再包一层会死锁；裸 PTX `cp.async.bulk` 则必须自己选一个线程。
- `mbarrier_init` 与首次使用之间必须有 `mbarrier_init_fence()` + CTA 同步；漏掉不报错，变成偶发挂起。

来源：ForgeKernel `hw_kb/cutedsl/sm90/elect_one.md`（Apache-2.0）。条目的认证状态：已验证（GPU 探针六个梯级全 PASS）；源码行号引自 cutlass-dsl 4.6.1。
