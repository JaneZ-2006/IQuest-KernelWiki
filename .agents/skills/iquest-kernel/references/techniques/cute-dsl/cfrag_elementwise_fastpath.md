<!-- tags: attention, gemm; symptoms: slow-math, load-sink; sm90: sm_90a; evidence: neutral; bound: memory, compute; role: diagnostic; needs: tensor-core; h20: untested -->
# cfrag_elementwise_fastpath：WGMMA 累加器上的逐元素段压到每元素 1 FFMA + 1 EX2 + 0.5 F2FP

**适用** 两次 WGMMA 之间对 f32 累加器（C-fragment）做「缩放 − 行广播统计量 → `exp2` → f32→f16 喂下一个 RS WGMMA」的注意力类 kernel。
**SM90** 需 sm_90a：对象是 WGMMA 的 C-fragment；其中「行量提升 + 单条 FFMA 进 EX2 + 成对打包转换」不依赖 WGMMA，普通逐元素段也能用。

## 症状
HGMMA 批次之间的 SASS 块明显长于约 3 条/元素：每元素出现多条 `F2F`/`H2F`/`I2F`/`IMNMX`/`MOV`/`LDG`（标量转换、每元素重取统计量、每元素整数运算）。`F2FP` 数 == 元素数说明打包退化成了标量转换。`SHFL` 不算症状（广播轴在 N 轴时它正是正确出路的足迹）。

## 做法
1. 视图只做 layout 复合，不搬数据（`convert_layout_acc_mn` / `convert_layout_acc_frgA`，出自 `quack/layout_utils.py:168-250`）。
2. 行统计量每行取一次，内层静态界全展开，循环体只剩 FFMA + EX2（**仅当广播轴落在累加器 M 轴**）：
```python
for r in cutlass.range_constexpr(cute.size(acc_mn, mode=[0])):
    stat = mStat[tCcC_mn[r, 0][0]]        # row statistic: fetched ONCE per row (hoist)
    for c in cutlass.range_constexpr(cute.size(acc_mn, mode=[1])):
        acc_mn[r, c] = cute.math.exp2(acc_mn[r, c] * SCALE - stat,
                                      fastmath=True)   # 1 FFMA + 1 MUFU.EX2
```
3. 成对打包 f32→f16，每对 1 条 `F2FP`：
```python
@dsl_user_op
def cvt_f16x2_f32(a, b, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT))
```
打包后的寄存器直接按 mma 的 A-fragment 形状重解释喂 RS WGMMA；RMEM A 操作数在发射前要 `warpgroup.fence()`。

CUDA C++ 对应物（本页自拟，CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 出 `F2FP.F16.F32.PACK_AB`；`cvt.rn.bf16x2.f32` 同样写法得 `F2FP.BF16.F32.PACK_AB`）：
```cpp
// lo = 内存里第一个 f16，hi = 第二个
__device__ __forceinline__ uint32_t cvt_f16x2_f32(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(lo), "f"(hi));
    return d;
}
```

## 判据
- `MUFU.EX2` 数 == 每线程元素数；`F2FP` 数 == 元素数 / 2。
- HGMMA 批次间非 HGMMA 指令 / 元素数 ≤ 约 3（先扣掉广播轴标量的取数指令）；≥6 说明混进了每元素慢路径。
- 这三项只管指令条数，管不了寄存器活跃区间，也管不了 smem 读侧量：N 轴广播时「1 LDS + 1 FFMA + 1 EX2 = 3/元素」正好过线，但读侧量卡在 `NSTAT × NELEM/4` 下界。条目对这一项用的是 NCU 计数器 `wpwi`（我们拿不到）；静态上只能看 `LDS` 条数是否降到 `NSTAT × JMAX` 量级、`SHFL` ≥ `2 × NELEM/4`（见 `cfrag_fused_pack_liveness` 机制 2b）。

## 上游数字
§(e) 探针（1 个 warpgroup，M=64、N=128，每线程 64 元素）：`PROBE PASS max_diff=1.19209e-07`，四项契约通过，三种取标量形式的 `MUFU.EX2` 数相同、指令数/元素相差 ≤ 1。删掉 f32 暂存、成对 `cvt` 直接写进 16 位 fragment：gate +0.6%，spill 由 0 变正（不省寄存器也不省时间）。没有相对基线的加速比。

## 陷阱
- `cvt.rn.f16x2.f32 d, a, b` 把 a 放高半、b 放低半；操作数必须写成 `$0, $2, $1`。bf16x2 同序，写反**不报错也不出 inf/nan**，只是相邻列对互换。
- 例子里 `rP = cute.make_fragment(acc_fA.shape, cutlass.Float16)` 另开整块 fragment，与 acc 的 fp32 同时存活，照抄在 240 寄存器预算下会 spill；原位打包见 `cfrag_fused_pack_liveness`。
- 不加 `fastmath=True` 走非 SFU 慢路径（多条指令而不是 1 条 `MUFU.EX2`）；逐标量 `F16(x)` 使块长翻倍。
- 同一 f32 值还要过第二个逐元素段时留在 f32 寄存器里传递，转 f16 再 `H2F` 展开 = 每元素白做 2 次转换。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cfrag_elementwise_fastpath.md`（Apache-2.0）。条目的认证状态：§(e) 与 bf16 半序两处为 GPU 探针认证通过（探针未随发布包含）；条目自注只管指令条数，须与 `cfrag_fused_pack_liveness`、`ew_segment_latency_schedule` 同时满足。
