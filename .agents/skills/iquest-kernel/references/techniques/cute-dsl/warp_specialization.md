<!-- tags: gemm, attention, any; symptoms: spill, reg-pressure; sm90: sm_90a; evidence: neutral; bound: compute; role: diagnostic; needs: tensor-core; h20: untested -->
# warp_specialization：producer/consumer warpgroup 分工，用 `setmaxnreg` 在 CTA 内挪寄存器预算

**适用** CTA ≥ 256 线程、warpgroup 角色不对称（一组搬数据，其余计算），且 consumer 的寄存器工作集超过 `floor(65536 / blockDim)`。
**SM90** 需 sm_90a：CUTLASS C++ 封装由 `__CUDA_ARCH_FEAT_SM90_ALL` 保护，非 `a` 目标下整条指令被 `#if` 掉。

## 症状
- 一个 SM90 CTA 最多 65536 个寄存器；每线程静态上限 = `floor(65536 / N)` 向下取整到 8 的倍数：384→168，512→128，256→256（封顶 255/256）。
- 决定性症状：有 `LDL` / `STL`（spill），而每线程寄存器数看起来「正常」。寄存器数是 CTA 平均值，「128×24 + 256×240」与「全员 168」读数相同，**不能**用它判断分工是否生效，只能看 spill 是否为 0。

## 做法
三件事缺一不可：kernel 内 dec/inc、launch 侧 `min_blocks_per_mp`、dec/inc 的位置。
位置规则：整个 kernel **只开一个**角色分支；dec/inc 是各自分支体的第一条语句；共享前导（smem 寻址、barrier 初始化、descriptor / pipeline 对象构造、全 CTA 同步）全部放在这个分支之前。

```python
WG_THREADS    = 128
NUM_THREADS   = 640          # 1 producer WG + 4 consumer WGs
PRODUCER_REGS = 32           # a multiple of 8
CONSUMER_REGS = 112          # 128*32 + 512*112 = 61440 <= 65536

    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    storage = smem.allocate(SharedStorage)   # shared prologue: before dec
    ...
    cute.arch.sync_threads()     # the whole-CTA sync also goes before the branch
    if warp_idx < 4:
        cute.arch.setmaxregister_decrease(PRODUCER_REGS)
        ...
    else:
        cute.arch.setmaxregister_increase(CONSUMER_REGS)
        acc = cute.make_rmem_tensor(..., cutlass.Float32)   # heavy state inside the branch

    _kernel(...).launch(grid=grid, block=[NUM_THREADS, 1, 1],
        min_blocks_per_mp=1, stream=stream)
```

PTX 是 `setmaxnreg.{inc,dec}.sync.aligned.u32 <imm>;`，CUTLASS C++ 封装是 `warpgroup_reg_alloc<N>` / `warpgroup_reg_dealloc<N>`；CUDA C++ 侧必须给完整的 `__launch_bounds__(maxThreads, minBlocksPerSM)`。下面的 CUDA C++ 写法不是条目原文，已在本地 CUDA 12.8 上 `-arch=sm_90a` 编译通过（只编译、未运行）：

```cpp
__global__ void __launch_bounds__(384, 1) ws_kernel(const int* in, int* out) {
    int warp = threadIdx.x >> 5;          // warp-uniform
    // shared prologue goes here, before the single role branch
    __syncthreads();
    if (warp < 4) {
#ifdef __CUDA_ARCH_FEAT_SM90_ALL
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n");
#endif
        /* producer */
    } else {
#ifdef __CUDA_ARCH_FEAT_SM90_ALL
        asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n");
#endif
        /* consumer */
    }
}
```

## 判据
- PTX 里 `.minnctapersm`、`setmaxnreg.dec`、`setmaxnreg.inc` 各出现一次（DSL 还有 `.reqntid`；本地 nvcc 12.8 编出的是 `.maxntid 384, 1, 1` + `.minnctapersm 1`，SASS 里是 `USETMAXREG.DEALLOC.CTAPOOL` / `USETMAXREG.TRY_ALLOC.CTAPOOL`）。
- `cuobjdump -res-usage`、SASS 里 `LDL` / `STL` 计数必须为 0。
- ptxas 若打印 `(C7508) Potential Performance Loss: 'setmaxnreg' ignored; unable to determine register count at entry`，说明指令被丢弃。

## 上游数字
- 认证探针只判 spill 与正确性：384 线程 CTA，每个 consumer 线程 192 个同时存活的 int32；有 `setmaxnreg` + `min_blocks_per_mp=1` 时 `LDL/STL == 0`，只有 `min_blocks_per_mp` 时 `LDL/STL > 0`。
- 位置探针（640 线程，32/112）：前导在 dec 之前 `LDL/STL == 0`，拆成两个 `if`（前导落在 dec 之后）`LDL/STL > 0`。
- 读数（同一棵树的评测，非独立认证）：档位从 104/192 改成 120/184，接收方 spill 减半，但耗时 0.4873 → 0.5059 ms；把一段工作从等待多的角色搬到最忙的角色，去掉 spill 后仍慢 6.9%（0.4173 → 0.4463 ms）。硬件型号条目未写。

## 陷阱
- 不给 `minBlocksPerSM` / `min_blocks_per_mp`：`setmaxnreg` 被静默丢弃，按统一上限编译，consumer 大量 spill。不要再叠加 `-maxrregcount`，两者会打架（已知现象：在第一条 WGMMA 处挂住）。
- `.inc` 会阻塞：`Σ(线程数 × 配额) ≤ 65536`，配额是 [24, 256] 内 8 的倍数；超额是死锁（超时被杀，无报错），不是 spill。dec 与 inc 之间不能隔着双方都要参加的 barrier。
- 谓词必须 warpgroup 一致（`.sync.aligned`）：不能用逐线程谓词，不能放在单线程分支里。
- 用运行时下标索引的寄存器数组会整体降到 local memory，预算再大也 spill；跨过 dec 点仍存活的重状态同理，要建在分支内部。

来源：ForgeKernel `hw_kb/cutedsl/sm90/warp_specialization.md`（Apache-2.0）。条目的认证状态：已认证（GPU 探针 `PROBE PASS max_diff=0.0`，四项契约通过；位置规则另有一项探针同样通过），DSL 4.4.2；「缺 `min_blocks_per_mp` 被丢弃」一条依据 NVIDIA 论坛官方答复，探针只作 INFO 不作裁决；角色搬移与档位的耗时是评测读数。
