<!-- tags: attention, reduction, elementwise; symptoms: slow-math, branch-loop; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# branch_free_select_mask：逐列有效位用谓词 + `FSEL` 做掩码，缩放折进喂 `EX2` 的 `FFMA`

**适用** 带掩码的 softmax / 行约化段：每列一个有效位决定分数「保留或作废」，随后做行 max、`exp2`、行和。
**SM90** 可用：只用 `setp` / `selp.f32` / `max.f32`，条目的认证探针在 sm90 树下。

## 症状
循环体（每线程 R 行 × K 列）的 SASS 里同时出现：
1. `I2F` ≥ K（sm_90 上也可能写成 `I2FP.F32.U32`，按前缀数）——有效位被转成了 0.0/1.0 再相乘。
2. `FSEL` ≈ 0。
3. 喂 `MUFU.EX2` 的是独立的 `FADD`（`s - m`），不是 `FFMA`。

以第 2、3 条为准：有效位若是优化器看得穿的单 bit，`I2F` 可能已被折成带谓词的 `FMUL`/`FFMA`（`I2F == 0`），但每列两条算术和 pass 3 的 `FADD` 还在。`I2F` 与 `MUFU` 同一吞吐档（每 SM 每拍 16 个结果，`FFMA` 是 128），K 个 `I2F` 直接叠在 R·K 个 `EX2` 的同一条管线上。

## 做法
掩码是选择不是算术；行 max 在**原始域**做，每行乘一次 `C` 得 `m·C`，`p = exp2(fma(s, C, −m·C))`。

CuTe DSL（条目原文；比较和选择必须写在同一段 asm 里，谓词不能跨 asm 块传递）：
```python
@dsl_user_op
def select_f32(cond, a, b, *, loc=None, ip=None) -> cutlass.Float32:
    """cond != 0 ? a : b   (cond: Int32; any non-zero integer counts as true)  -> one FSEL"""
    return cutlass.Float32(llvm.inline_asm(
        T.f32(),
        [cutlass.Int32(cond).ir_value(loc=loc, ip=ip),
         cutlass.Float32(a).ir_value(loc=loc, ip=ip),
         cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $1, 0;\n\tselp.f32 $0, $2, $3, p;\n}",
        "=f,r,f,f",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
```
`select_f32_gt(x, y, a, b)` 同形，asm 为 `setp.gt.f32 p, $1, $2; selp.f32 $0, $3, $4, p;`，约束串 `"=f,f,f,f,f"`。

段的形态（条目原文节选）：
```python
C = 0.7213475; PARK = -1.0e30; NEG_TEST = -1.0e29
bit = h & (1 << c)         # non-zero means valid; do not .to(Float32)
s[(r, c)] = select_f32(bit, x[(r, c)], PARK)        # FSEL, raw domain
m = fmax(m, s[(r, c + 1)])                            # FMNMX, raw domain
alpha = cute.math.exp2((m_old - m) * C, fastmath=True)   # subtract first, then multiply
mc = m * C                                                # one FMUL per row
mu = select_f32_gt(m, NEG_TEST, mc, 0.0)                  # empty-row guard
pv = cute.math.exp2(s[(r, c)] * C - mu, fastmath=True)   # one FFMA feeds EX2
```

CUDA C++ 对应物（同一组 PTX 指令；本页自拟，CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 出 `FSEL`）：
```cpp
__device__ __forceinline__ float select_f32(int cond, float a, float b) {
    float d;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %1, 0;\n\tselp.f32 %0, %2, %3, p;\n}"
        : "=f"(d) : "r"(cond), "f"(a), "f"(b));
    return d;
}
```

## 判据
循环体内：`I2F == 0`；`FSEL ≥ R·K`；除回边外无 `BRA`/`BSSY`；`FADD` 至少减少 R·K 的四分之三；`FADD + FFMA + FMUL + I2F` 合计减少 ≥ 2·K；`MUFU.EX2` 数不变；`LDL == STL == 0`。数值与旧形式不逐位相等（相对误差 1e-6 量级）。

## 上游数字
认证探针（每线程 2 行 × 16 列，1024 趟，2 CTA/SM × 256 线程）：门限 `t(i2f)/t(sel) ≥ 1.03` 通过，max_diff=7.46e-06。段若是延迟受限（1 CTA/SM + 15 深串行 `FMNMX`/`FADD` 链）：`t(I2F form)/t(select form) = 0.993`，SASS 变了但时钟不动。有效位可被看穿时的首轮读数：时钟仍差约 5%。

## 陷阱
- 停放值用有限大负数（`-1e30`），不要 `-inf`（空行得 NaN）；空行守卫 `mu = (m > NEG_TEST) ? m·C : 0` 也必须是 select，否则空行每列 `exp2(0)=1`。
- 重标因子写 `(m_old − m) · C`，不要写 `fma(m_old, C, −m·C)`：停放值量级 1e30 时残差约 1e22，`exp2` 直接出 inf/0。
- 运行时 `if` 不保证降成 `FSEL`，可能留下 `BSSY`/`BRA`；`(h >> c) & 1` 多一条 `SHF`，直接用 `h & (1 << c)` 当谓词源。
- 只有段是发射受限时才见效（每个调度器 ≥ 4 个 warp、约化链写成 4 深的树）；时钟不动先查是否延迟受限，不要回退形式。

来源：ForgeKernel `hw_kb/cutedsl/sm90/branch_free_select_mask.md`（Apache-2.0）。条目的认证状态：已验证（GPU 探针通过，五项契约全过，max_diff=7.46e-06）；运行时 `if` 变体只报读数、不作保证。
