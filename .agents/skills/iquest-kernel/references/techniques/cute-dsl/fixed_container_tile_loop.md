<!-- tags: attention, gemm; symptoms: spill, reg-pressure; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# fixed_container_tile_loop：寄存器工作集在 tile 循环外只建一次、逐 tile 覆写，使峰值等于各容器之和

**适用** flash-attention 形状的主循环：一个常驻的大累加器 + 每个 tile 重建的小累加器 + 打包后的片段，在紧的 `setmaxnreg` 预算下跨 tile 循环。
**SM90** 需 sm_90a：角色分区预算靠 `setmaxnreg`（DSL 里是 `cute.arch.setmaxregister_increase/_decrease`）；「总量 ≤ 预算 + 容器复用」的思路本身与指令无关。

## 症状
- 主循环的浮点工作集超过 `setmaxnreg` 预算，MMA 包络内出现 `LDL/STL`。
- 试过「转换后尽早释放上游值」来消 spill 但无效。

## 做法
零 spill 来自「精确的总量 ≤ 预算 + 容器复用」，不是来自「中途释放」。
1. 容器在 tile 循环**外**创建一次：完全展开的 SSA 值列表（下标全部编译期）或常驻 fragment；每个 tile 的新数据**覆写同一个容器**（累加器以 clear-accum 语义重装）。
2. 打包出 bf16 副本后，fp32 原值可以一直活到延迟 rescale 重读的位置——只要「大累加器 + 小累加器 + 打包副本 + 标量」总量在预算内，三者同时存活是设计而非事故，不要为释放而释放。
3. 编译链（DSL→LLVM→ptxas）忠实于这个形状：逐 tile 覆写的直线代码寄存器只分配一次并跨循环复用。

条目的骨架（认证探针 F 变体的原型，探针本身未随发布）：

```python
rO = [cutlass.Float32(0.0) for _ in range(128)]     # resident accumulator: created once outside the loop
for t in cutlass.range_constexpr(T):
    p = s                                            # per-tile serial production chain
    rP = []
    for i in cutlass.range_constexpr(32):
        p = p + ...                                  # overwrite semantics: does not read the old rP
        rP.append(p)
    rS = [rP[i].to(cutlass.BFloat16) for i in range(32)]     # pack
    for k in cutlass.range_constexpr(128):
        rO[k] = rO[k] + rS[k % 32].to(cutlass.Float32)       # consume
    for i in cutlass.range_constexpr(32):            # deferred rescale: re-read the fp32 originals
        rO[(i*4+t) % 128] = rO[(i*4+t) % 128] + \
            (rP[i] * cutlass.Float32(0.25)).to(cutlass.BFloat16).to(cutlass.Float32)
    s = rP[31] - rP[30]                              # cross-tile data dependency (serialises the tiles)
```

条目没有给出 CUDA C++ 写法；对应的 PTX 指令名是 `setmaxnreg`。

## 判据
- SASS 里 MMA 包络内 `LDL/STL == 0`。
- spill 计数是整个 kernel 的总和，先按位置做直方图（按 MMA 包络和 setmaxnreg 的 dec/inc 标记分区），再归因到具体角色区。

## 上游数字
- GPU 认证探针：预算 216、容器总和 176 字、8 个 tile，F（容器形式）`LDL/STL == 0` 且数值与 numpy 模型 bit-exact；对照 C（多 64 个不可重物化的活值）`LDL/STL == 70`，说明预算确实起约束作用。
- 分区读数的实测：某 kernel 主循环 211/216、包络内零 spill，全部 133 条 `LDL/STL` 都在 72 寄存器 producer 区的地址簿记里（每 CTA 一次，性能占比可忽略）。
- 完全展开 8 次的 tile 循环使地址/整数临时量多约 20 字。
- 没有计时认证（只有 spill 计数和数值）。

## 陷阱
1. 「就地打包能降低峰值」已被证伪；转换步骤不会替你腾出寄存器，只有总量预算设计有效。
2. 按 spill 总数归因会把预算花在不是病灶的角色区上；每个 `setmaxnreg` 角色区有自己的预算（如 72/216）。
3. 完全展开的 tile 循环要付地址税；容器总和贴近预算时保留真实循环（`cutlass.range`）或把展开数减半。
4. 容器是 SSA 列表时下标必须全是编译期的（`range_constexpr`）；运行期下标会把 fragment 降级到 local memory。

来源：ForgeKernel `hw_kb/cutedsl/sm90/fixed_container_tile_loop.md`（Apache-2.0）。条目的认证状态：GPU 认证，探针 `PROBE PASS` ×5 项契约（setmaxnreg 四件套在 PTX 中实测存在，F/C 两变体与 numpy 模型 bit-exact）；分区读数另由单独的 GPU 探针测得；条目未注明 DSL 版本。
