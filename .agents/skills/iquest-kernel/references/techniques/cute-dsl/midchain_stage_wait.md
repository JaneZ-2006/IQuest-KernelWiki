<!-- tags: attention, gemm, gather-select; symptoms: sync-stall; sm90: sm_90a; evidence: gain; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# midchain_stage_wait：一条 MMA 链跨两个半深度 stage 时，把第二个 stage 的等待放到链中间，让已发出的 MMA 盖住等待

**适用** 一个 smem stage 只装 MMA 链 K 深度的一部分（如 64 行 × 半个 d），一条 QK 链要消费两个 stage；且 producer 是比 consumer 慢的逐行 gather。稠密 attention / GEMM（一链一 stage、producer 领先）不适用。
**SM90** 需 sm_90a：示例是 WGMMA 异步链（`HGMMA`）+ mbarrier；「等待只能藏在已发出、在途的 MMA 里」的思路与指令无关。

## 症状
- SASS 按程序顺序 `re.findall(r"\b(HGMMA|SYNCS\.PHASECHK)")`：两个 `SYNCS.PHASECHK` 自旋**相邻成对**出现在 HGMMA 序列前（`…SS 32H…`）；健康形式是 `…16H SS 16H…`。
- 几何上 stage 的 K 深度 < MMA 链的 K 深度。
- 条目的角色暴露账本里 `spin` 占比远高于参考（认证树 52.9% 对参考 0.2%）——我们拿不到。

## 做法
- 循环顶：`wait(stage0); wait(stage1); 32×MMA; …`——两个 stage 都齐了才能发第一条 MMA，等待完全暴露。
- 链中：`wait(stage0); 16×MMA; wait(stage1); 16×MMA; commit; wait_group(0)`——等 stage1 时前 16 条 MMA 在途。

```python
# stage = 64 key x 256 d (half of d=512); one QK over 64 keys spans two stages
QK_SEG = 256 // 16                 # 16 x HGMMA.64x64x16 per d-slab
for t in cutlass.range(n_trip):
    cute.arch.mbarrier_wait(mbar + (FULL + slab0), t & 1)      # only the FIRST wait here
    atom.set(warpgroup.Field.ACCUMULATE, False)
    warpgroup.fence()
    for kb in cutlass.range_constexpr(QK_SEG):                  # segment 1: slab0 in flight
        cute.gemm(atom, acc_s, dA[(None, None, kb)], dB[(None, None, kb, slab0)], acc_s)
        atom.set(warpgroup.Field.ACCUMULATE, True)
    # the mid-chain wait: 16 MMAs are already issued when this spins
    cute.arch.mbarrier_wait(mbar + (FULL + slab1), t & 1)
    for kb in cutlass.range_constexpr(QK_SEG):                  # segment 2
        cute.gemm(atom, acc_s, dA[(None, None, QK_SEG + kb)], dB[(None, None, kb, slab1)], acc_s)
    warpgroup.commit_group()
    warpgroup.wait_group(0)
```

`acc_s` 跨等待保持存活（两段累加进同一组寄存器），不能在等待处 spill / 重置。等待前不需要 `commit_group()`。对应 PTX：`mbarrier.try_wait` / `wgmma.commit_group` / `wgmma.wait_group`；条目没有给 CUDA C++ 写法。

## 判据
- SASS 序列读成 `…16H SS 16H…`；`HGMMA` 条数和 `LDL/STL` 与改前相同（只挪了一条等待）。
- 同树只挪一条 `mbarrier_wait` 的 A/B 计时：`top` 明显慢于 `mid`。
- 等待前加 `warpgroup.commit_group()` 的 cubin sha 不变——收益完全来自程序顺序。

## 上游数字
H100、cutlass-dsl 4.6.1，gather-attention 认证树，同作业三轮：mid 3.4103 / 3.4103 / 3.4105 ms，top 3.6542 / 3.6542 / 3.6547 ms → 时间 +7.2% / ratio −6.7%，三轮抖动 < 0.02%，HGMMA 条数（44）和 LDL/STL（20/20）两版相同。
上限：16 条 `HGMMA.64x64x16` 约值 0.24 ms/kernel，位置收益正好 3.654 − 3.410 = 0.244 ms；`spin` 暴露 mid 1.129 ms、top 1.233 ms 几乎不动。

## 陷阱
1. 位置能藏掉的等待 = 在途 MMA 的执行时间，一条也不多。producer 落后约 1.1 ms 时它只吞掉 0.24 ms，剩下的要在 producer 侧解决（供给深度、下标预取、地址链）；继续挪 consumer 的等待不会更快（条目观察到一轮退化 −17.9%）。
2. 把 stage 的几何读错（读成「32 行 × 全深度」）就没有「链中」可言：一链一 stage，等待自然在顶部。先看几何，再看位置。
3. 用 `commit_group` 求「更强的在途」无效，cubin 不变；在途的是已发出的 HGMMA，不是 group。
4. 稠密经验里循环顶等待是常态，「两个自旋相邻」只有在 stage 深度 < 链深度时才是问题。

来源：ForgeKernel `hw_kb/cutedsl/sm90/midchain_stage_wait.md`（Apache-2.0）。条目的认证状态：✅ Verified，GPU 探针认证（H100，cutlass-dsl 4.6.1 镜像），三变体 × 三轮，`PROBE PASS top delta_vs_base=-6.69% gates=ok`；探针未随发布。
