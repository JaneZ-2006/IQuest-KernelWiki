<!-- tags: any; symptoms: none; sm90: yes; evidence: static; bound: any; role: method; needs: none; h20: untested -->
# ptx_escape：DSL 没封装的 PTX 指令 / 修饰符，用 `llvm.inline_asm` 直接发射，并用 SASS 助记符计数确认真的发出去了

**适用** 目标 SASS 里要出现某条指令或修饰符（`cp.async` 的 `.L2::256B`、`cp.reduce.async.bulk`、`shfl.sync.idx`、`cvt.rn.f16x2.f32` 等），但 CuTe DSL 的 op 构造参数里找不到。
**SM90** 可用：这是通用的发射通道；具体指令是否可用取决于该指令本身。

## 症状
- 与参考实现的 SASS 相比，差别是**修饰符或指令变体**（同一指令族、不同修饰），不是结构差别。
- 这类差别**数值上不可见**：带不带修饰符结果相同，正确性永远通过；从寄存器数 / launch trace 也看不出来，只能数 SASS 助记符。

## 做法
按阶梯逐级给结论，不许直接跳到「工具链限制」：
- **A DSL 旋钮**：op 的构造函数有没有这个参数、枚举有没有这个成员。先打印 `inspect.signature(Op.__init__)` 和 `dir(module)` 原文（凭记忆写的名字如 `CG` / `L2` 多半不存在，正确的名字 `GLOBAL` 就在打印里）。
- **B 内联 PTX**：用下面的通道发射，查 SASS 足迹与正确性。
- **C 工具链限制**：只有 A、B 都实测为无才能写。

调用约定：`@dsl_user_op` 带 `loc`/`ip`；操作数用 `.ir_value(loc=loc, ip=ip)`；asm 用 `$0,$1,...` 占位（`AsmDialect.AD_ATT`）；约束串与占位符一一对应（`"l"` = 64-bit 整数即 gmem 地址，`"r"` = 32-bit 整数即 smem 窗口地址 / 标量，`"f"` = fp32，`"=r"` / `"=f"` = 输出且排在最前）。

```python
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T

# 1) No operands, side effects only: commit / wait kind
@dsl_user_op
def cp_async_wait_group(n, *, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.wait_group %d;" % int(n), "",
                    has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)

# 2) Address operands: a modifier the DSL op lacks (here the L2 prefetch width of cp.async)
@dsl_user_op
def cp_async_16_l2_256(dst_smem_addr, src_gmem_addr, *, loc=None, ip=None):
    """dst: Int32 (shared::cta window address); src: Int64 (global). 16 B aligned."""
    llvm.inline_asm(
        None,
        [dst_smem_addr.ir_value(loc=loc, ip=ip),
         src_gmem_addr.ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global.L2::256B [$0], [$1], 16;",
        "r,l",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)

# 3) A return value: an intrinsic the DSL does not export
@dsl_user_op
def cvt_f16x2_f32(a, b, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip),
         cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
```

地址来源：gmem 用 `tensor.iterator.toint()`（Int64），smem 同一调用给出 shared 窗口地址（Int32）。

CUDA C++ 对应物（不是条目原文，C++ 里占位符是 `%n`；nvcc 12.8 `-arch=sm_90a` 编译验证，SASS 得到 `LDGSTS.E.BYPASS.LTC256B.128`、`LDGDEPBAR`、`DEPBAR.LE`、`F2FP.F16.F32.PACK_AB`）：

```cpp
uint32_t dst = (uint32_t)__cvta_generic_to_shared(&buf[threadIdx.x * 4]);   // 16 B aligned
asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst), "l"(src_ptr) : "memory");
asm volatile("cp.async.commit_group;" ::: "memory");
asm volatile("cp.async.wait_group 0;" ::: "memory");
uint32_t packed;
asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(a), "f"(b));
```

## 判据
让 JIT 保留 cubin（`CUTE_DSL_KEEP_CUBIN=1`、`CUTE_DSL_DUMP_DIR=<dir>`），`nvdisasm -c` 或 `cuobjdump -sass` 后数助记符，例如 `len(re.findall(r"\bLDGSTS\.E\.BYPASS\.LTC256B", sass))` 应等于发射点个数。`.cg`（绕过 L1）在 SASS 里是 `BYPASS`，`L2::256B` 是 `LTC256B`，是两个独立的位；DSL 的 `cache_mode` 只控制前者。

## 上游数字
没有计时认证（本条是通用规则）。足迹读数：cp.async cache-hint 探针 `LDGSTS.E.BYPASS.LTC256B.128 x128`；手工 swizzle 的地址 `PROBE PASS`，线性地址 `PROBE FAIL`。修饰符的价值要在同作业交错 A/B 里单独定价，并写明承重条件。

## 陷阱
1. DSL 里占位符是 `$n` 不是 `%n`（`AD_ATT` 下 `%0` 解析失败）；约束串顺序 = 占位符顺序，类型写错不一定编译失败，而是运行期地址错。
2. 无返回值的 asm 漏了 `has_side_effects=True` 会被当死代码删掉，表现为「什么都没发生，足迹为 0」。
3. swizzle 过的 smem：对切片后的张量取 `.iterator.toint()` 得到的是**未 swizzle 的线性窗口地址**，直接交给 asm 则足迹对、数据错。要么在 asm 里手工做同样的 swizzle（128 B swizzle：字节地址 bits[4,7) ^= bits[7,10)，即 `t = (addr >> 3) & 0x70; addr ^= t`），要么从非 swizzle 的线性视图取地址。
4. 文件级不能有 `from __future__ import annotations`；op 参数名、`llvm` 模块路径、`T` 的导入位置随 DSL 版本变化，每个用例在新镜像上要先跑自己的探针。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ptx_escape.md`（Apache-2.0）。条目的认证状态：三种形式各由一个 GPU 探针认证（s2g bulk-reduce、cp.async gather `PROBE PASS max_diff=0.0`、cp.async cache-hint 含足迹检查；形式 3 见其 `cfrag_elementwise_fastpath` 条目），探针未随发布；条目未注明 DSL 版本并自述示例会随版本失效。
