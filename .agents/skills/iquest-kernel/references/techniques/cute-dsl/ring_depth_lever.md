<!-- tags: gemm, attention; symptoms: sync-stall; sm90: yes; evidence: neutral; bound: compute; role: diagnostic; needs: async-pipeline; h20: untested -->
# ring_depth_lever：手搭 mbarrier 环的「深度」旋钮——改哪一行、smem 账怎么算、怎么验证、什么时候根本没用

**适用** 已经有 producer/consumer 分工、每个 stage 一对 full/empty mbarrier 的手写流水（stage 下标 `i % X_STAGE`，phase `(i // X_STAGE) % 2`）。加深让 producer 多领先几块，变浅给别的环腾共享内存。
**SM90** 可用：mbarrier 的 phase 语义（到达计数满则翻转，`try_wait` 按奇偶查询）是 sm_90 的 PTX 机制，条目来自 sm90 树。

## 症状
- consumer 卡在某个环的 **full wait** 上（producer 的 arrive 落在 consumer 的 wait 开始之后；mbarrier wait 的停顿集中在这个环）。**先证明这是瓶颈边，再改深度**。
- 反向：smem 到顶需要空间时，先把不在瓶颈边上的小表环变浅。

## 做法
写法做成与深度无关：每个环一个编译期常量，下标/phase/读视图都不含硬编码深度。条目的最小形式（CuTe DSL）：

```python
A_STAGE, B_STAGE = 3, 3           # changed from 2 / 5
@cute.struct
class Storage:
    b_af: cute.struct.MemRange[cutlass.Int64, A_STAGE]
    b_ae: cute.struct.MemRange[cutlass.Int64, A_STAGE]
    sA: cute.struct.Align[cute.struct.MemRange[f16, CHUNK * CHUNK * A_STAGE], 1024]

@cute.jit
def _bar_wait(bar, phase):               # non-blocking try-wait + explicit tight spin
    ok = cute.arch.mbarrier_try_wait(bar, phase)
    while ok == 0:
        ok = cute.arch.mbarrier_try_wait(bar, phase)

for i in cutlass.range(n_chunks):
    s = i % A_STAGE
    p = (i // A_STAGE) % 2
    _bar_wait(_bar(b_af, s), p)          # consumer: wait for chunk i's full
    ...
    cute.arch.mbarrier_arrive(_bar(b_ae, s))   # arrive count does not change with depth
```

每次改深度都要结一次 smem 账：`Σ(每个面 × 深度 × 每 stage 字节) == dynamic smem ≤ shared_mem_config_size`。条目的一次改动：两个 64×64 16-bit 面的环 2 → 3（+16,384 B），超过当时 14,336 B 的余量，所以同时把两个小表环 5 → 3（−2,048 B）；dynamic smem 186,368 → 200,704 B，正好等于上限，不报错。

## 判据
- 直接足迹只有 dynamic smem 字节数和 barrier 对象数（例中 46 → 42）。
- 与深度无关的写法下，寄存器档位、arrive 计数、wait 目标、释放点**都不应变**；变了说明某处硬编码了深度。
- 两类失败都不是数值错误，要分别打：① 一个 chunk 都不回绕的最小形状（例中 N=128）——此时崩只能是 smem 超限；② chunk 数不是奇数深度倍数的形状（例中 N=1024 = 16 块，16 不是 3 的倍数），让不同深度的环 phase 失步；③ 生产形状连跑两次。

## 上游数字
四个 warpgroup（一个拷贝 producer、一个逐块串行的中间角色写两个输出环、两个 consumer）的结构上，输出环 2 → 3：gate window 0.435 → 0.4379 ms（**+0.67%，无价值**）。条目结论：该结构下环深不是杠杆，中间角色能领先多少由它自己的段长决定。硬件型号条目未写；探针为 `PROBE PASS max_diff=n/a`。

## 陷阱
- 被同一角色一起等待的环必须一起加深；只加深一个，另一个的释放边照样卡住，加深的白占 smem。
- barrier 数组放在 1024 B 对齐的面**之前**时落在对齐填充里，不进 smem 账（例中 42 × 8 B）；挪到面之后就要重算。
- 可以正好等于上限，超 1 字节就是 launch 失败。
- 非 2 的幂深度本身没问题，问题在测试形状：只跑一块、或块数是所有深度的公倍数时 phase 永远同步，错的 stage 步长会藏住。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ring_depth_lever.md`（Apache-2.0）。条目的认证状态：一次 KEEP 评测（NCU dossier 读数 + gate window，评测作业号未记录），整核探针在三个形状上 `PROBE PASS max_diff=n/a`（探针未随发布）；条目只给出 CuTe DSL 写法，未给 CUDA C++ 封装名；未注明 DSL 版本。
