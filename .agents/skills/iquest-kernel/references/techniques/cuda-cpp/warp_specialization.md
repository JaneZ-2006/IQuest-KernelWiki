<!-- tags: gemm, attention, fp8-quant, any; symptoms: spill, reg-pressure; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# warp_specialization：用 `setmaxnreg` 在 warpgroup 之间按角色重新分配寄存器，让重角色不 spill

**适用** warp-specialized kernel：轻角色（单线程发 TMA / MMA 的 warp，只要几十个寄存器）和重角色（epilogue / 逐元素 warpgroup，要 200+）共处一个 CTA。
**SM90** 需 sm_90a：`setmaxnreg` 需要架构专有目标。本地 CUDA 12.8 以 `-arch=sm_90a` 编译条目写法（384 线程、24 / 224 / 256）得到 3 条 `USETMAXREG`、REG 168（仅编译，未运行）；条目的 spill / 挂起读数是在 B200（sm_100a）上测的。

## 症状

- `cuobjdump -res-usage` 里 REG 正好等于入口上限（如 168），`STACK > 0`，SASS 里有 `LDL` / `STL`，且 spill 集中在某一个角色的分支里。
- 已经写了 `setmaxnreg`，SASS 里却**找不到 `USETMAXREG`**（被 ptxas 丢掉了）。

## 做法

一个 SM 有 64K 个 32 位寄存器。ptxas 按 `__launch_bounds__` 给整个 kernel 定一个统一入口上限（384 线程、每 SM 1 个 CTA → floor(65536 / 384) 向下取到 8 的倍数 = 168）。`setmaxnreg.{dec,inc}.sync.aligned.u32 N` 在运行时把 CTA 的寄存器池在 warpgroup 间重新分配：轻角色 `dec` 让出，重角色 `inc` 取走；ptxas 按新上限分配每个 `setmaxnreg` 之后的代码段。N 是 [24, 256] 内 8 的倍数。

```cpp
// fk-cuda-cflags: -lineinfo
// 384 threads = 3 warpgroups: WG0 light role (24), WG1 / WG2 heavy roles (224 / 256).
// 24*128 + 224*128 + 256*128 = 64512 = 384 * 168 (pool = thread count x entry cap, not 65536).
#define SETMAXNREG_DEC(R) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R))
#define SETMAXNREG_INC(R) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R))

__global__ void __launch_bounds__(384, 1)        // minBlocks is required: without it setmaxnreg is silently dropped
k_ws(const uint32_t* in, uint32_t* out, int iters) {
  const int wg = threadIdx.x / 128;               // a warpgroup-uniform predicate
  // ... shared prologue (smem / mbarrier init, TMEM allocation, etc.) ...
  __syncthreads();                                // CTA-level sync goes [before] the role branch
  if (wg == 0) {
    SETMAXNREG_DEC(24);                           // first statement of the branch; executed by all 4 warps
    /* the light role's whole persistent loop lives inside this branch */
  } else {
    if (wg == 1) { SETMAXNREG_INC(224); } else { SETMAXNREG_INC(256); }
    /* the heavy roles' whole persistent loops live here */
  }
  // nothing is done after reconverging below the branch: which cap the reconverged region is compiled against is out of your control (see gotcha 4)
}
```

布局规则：共享序幕 → 一次角色分支 → 每个角色自己的常驻循环留在分支内 → 分支永不汇合（收尾也写进各自分支）。（注释里的 TMEM 是 sm_100 的，与本技巧无关。）

## 判据

`cuobjdump -sass`：每个角色一条 `USETMAXREG`（`USETMAXREG.DEALLOC.CTAPOOL 0x18` = dec 24，`USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0x100` = inc 256），重角色分支里 `LDL` / `STL` 为 0。`cuobjdump -res-usage` 的 REG 仍显示入口上限（168），这是正常的。被丢弃时 ptxas 只给一条警告（本地 12.8 的文本：`(C7508) Potential Performance Loss: 'setmaxnreg' ignored; unable to determine register count at entry.`），一律以 SASS 里有没有 `USETMAXREG` 为准。

## 上游数字

B200 probe（只测 spill 和正确性，**没有计时认证，端到端收益未认证**）：
- 不用 `setmaxnreg` 的对照：`ldl=96 stl=95 reg=168`；fused 布局：`usetmaxreg=3 ldl=0 stl=0 reg=168`；split 布局（先调预算、汇合、再分角色）：`usetmaxreg=3 ldl=381 stl=380`，STACK 784，761 条 spill 指令全部落在最后一条 `USETMAXREG` 之后的汇合区。
- `__launch_bounds__(384)`（无 minBlocks）：usetmaxreg=0，ldl/stl 101 / 100；完全不写 launch bounds：usetmaxreg=0，reg=254，384 线程 launch 直接失败（`cudaErrorLaunchOutOfResources`，701）。

## 陷阱

1. 只写 `__launch_bounds__(384)`（没有 minBlocks）时 ptxas 静默丢弃 `setmaxnreg`；必须写 `__launch_bounds__(threads, 1)`。
2. `.inc` 总和的上限是「线程数 × 入口上限」，不是 65536：384 线程时池 = 64512。32 / 224 / 256（和 = 65536）能编译、SASS 结构相同，但运行时**挂起**（`TRY_ALLOC` 自旋重试，永远拿不到，25 s 超时），没有任何报错。
3. 谓词必须 warpgroup-uniform，且 4 个 warp 都要执行到（`.sync.aligned`）：用 `threadIdx.x / 128` 这类量，不要放进 `elect` / 单线程块；dec / inc 放在各自分支的第一条语句，二者之间不要有 barrier。
4. 两个 warpgroup 共用的代码按较低的配额规划（条目注明这一点没有单独的 probe 读数）；动态下标的寄存器数组仍会进 local 内存，`setmaxnreg` 救不了。

来源：ForgeKernel `hw_kb/cuda/sm100/warp_specialization.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（6 个 contract 全部 PROBE PASS，probe 未随发布包提供），覆盖静态上限来源、ptxas 何时静默丢弃、角色分支布局、池超配时的挂起形态；端到端性能收益、`setmaxnreg` 与 cluster / 2-CTA 的交互未认证；未在 sm_90 设备上认证。
