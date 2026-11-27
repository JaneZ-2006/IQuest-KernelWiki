<!-- tags: any, reduction, elementwise; symptoms: branch-loop; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# strided_loop_static_trip_guard：「线程不够就多绕几圈」的循环，用编译期圈数 + 运行时 guard 得到直线 SASS

**适用** 每线程的跨步循环 `for (o = threadIdx.x; o < n; o += kThreads)`（跨 warp 约化的写回、epilogue 写回、输出数多于线程数时多绕一圈），循环体是 load / store / 约化，且 n 有编译期上界（模板参数 / `constexpr` tile 数）。
**SM90** 可用：纯 C++ 写法，不依赖任何 sm_100 指令；但指令计数是在 sm_100 上读的，sm_90 上要重新读 SASS。

## 症状
SASS 里有向后的 `BRA`（目标地址 < 自身地址；kernel 末尾 `EXIT` 之后的自跳不算），而你以为这段已经展开了。源码里循环步长是线程数、上界含运行时值；给它加 `#pragma unroll` 后 SASS 一条指令都不变。

## 做法
圈数取编译期的 `ceil(MAX / kThreads)`，用运行时 n 给循环体加 guard；guard 只产生向前分支或谓词，不产生回跳。
```cpp
// kMaxOut: compile-time upper bound on the number of outputs; n_out: runtime value, <= kMaxOut
template <int kMaxOut, int kThreads>
__device__ __forceinline__ void strided_outputs(int n_out) {
    constexpr int kTrips = (kMaxOut + kThreads - 1) / kThreads;     // compile time
#pragma unroll
    for (int it = 0; it < kTrips; ++it) {
        const int o = threadIdx.x + it * kThreads;
        if (o < n_out) {
            // ... process output o (inner fixed-length loops likewise #pragma unroll + compile-time length) ...
        }
    }
}

// Counter-example (numerics right, SASS has a backward jump; the same with #pragma unroll):
//   for (int o = threadIdx.x; o < n_out; o += kThreads) { ... }
```

## 判据
`cuobjdump -sass`，在目标函数里数向后的 `BRA`（解析出的目标地址 < 本指令地址，排除末尾自跳），应为 0；同时记下总指令数。四种写法数值按字节相同，`max_diff` 看不出形状问题，只能靠 SASS 普查。

## 上游数字
B200（sm_100）探针，两个模板实例（小 / 大 tile 数；大实例输出多于线程，要两圈），总指令 / 向后跳 / `BRA`：
- 运行时上界循环：216 / 1 / 3，248 / 1 / 3；加 `#pragma unroll` 完全相同。
- 编译期圈数 + guard：**120 / 0 / 1**，**192 / 0 / 2**（总数降 44% / 23%）。
- 再把被 guard 的 load 改成 PTX `@p ld` 谓词：指令数与 `BRA` 数不变，第一条 `LDG` 反而更晚（30 → 37、41 → 51），此步无收益。
- 第一条 `LDG` 没有因直线化而提前：小实例 29 → 30，大实例 35 → 41（指令序号）。
**没有计时认证**：探针不计时；整核里同类改动与其它 prologue 改动捆绑提交，gate 0.009 → 0.0088 ms，无法单独归因。

## 陷阱
- guard 不能删：编译期圈数是上界，`o >= n_out` 的那一圈必须什么都不读不写（探针把输出预填 NaN 来检查越界位置确实没被写）。
- 上界取紧：越松展开的副本越多、代码越大；让模板参数直接决定上界。
- 直线化不会把首次访存提前；要让 `LDG` 早出现，另外调整入口处地址算术的顺序并在 SASS 里核实。
- 反向场景：寄存器供数的 `mma.sync` HMMA 段在操作数循环不变时，直线展开会在每条 HMMA 前产生寄存器搬移，放回运行时圈数的卷起循环反而归零——那里不要为了「去掉回跳」而展开。

来源：ForgeKernel `hw_kb/cuda/sm100/strided_loop_static_trip_guard.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（7 条契约全部 PROBE PASS，探针未随发布提供），覆盖四种写法数值按字节一致与 SASS 普查；任何计时收益均未认证。
