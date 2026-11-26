<!-- tags: gather-select, attention; symptoms: spill, load-sink, reg-pressure; sm90: yes; evidence: static; bound: memory, compute; role: technique; needs: none; h20: untested -->
# cp_async_predicated_zfill：`cp.async` 的 src-size 操作数让无效行由硬件写 0 且不读源，趟数改成运行时值

**适用** 按行 gather 的行集合里混有无效行（下标 `-1`、或有效行数小于容量），现在的做法是把无效行夹到某个合法行照搬、再在消费侧用掩码抹掉。
**SM90** 可用：`src-size` 是 `cp.async` 的第四个操作数（CUTLASS C++ 封装 `cutlass::arch::cp_async_zfill<SizeInBytes, CacheOperation>`，`cutlass/arch/memory_sm80.h`）。

## 症状
- 有效行数变少时耗时不随之下降（趟数是编译期常量，无效行的 `LDGSTS` 照发）；全有效的构造上完全看不出来。
- 已在零填充但生产者角色（`setmaxnreg.dec` 之后）`cuobjdump -res-usage` 的 `STACK` > 0、SASS 有 `LDL`/`STL`，且 `STL` 落在填充循环的拷贝行 / 地址行：每个拷贝各自物化一个目的地址，被提到循环外常驻。

## 做法
```
cp.async.cg.shared.global [dst], [src], cp-size, src-size;
```
硬件从 `src` 读 `src-size` 字节，目的端剩余字节写 0。`src-size` 可以是寄存器：有效 → 16，无效 → 0（16 B 全零、不产生源读）。

CuTe DSL（条目原文）：
```python
@dsl_user_op
def cp_async_16_zfill(dst_smem_addr, src_gmem_addr, src_bytes, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [dst_smem_addr.ir_value(loc=loc, ip=ip),
         src_gmem_addr.ir_value(loc=loc, ip=ip),
         src_bytes.ir_value(loc=loc, ip=ip)],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)

n_trips = (n_valid + ROW_TEAMS - 1) // ROW_TEAMS      # runtime value
for t in cutlass.range(n_trips):                      # scf.for, not range_constexpr
    r  = t * ROW_TEAMS + team
    j  = mIdx[r]                                      # source row index (dynamic, -1 = invalid)
    ok = (j >= 0) & (r < n_valid)
    row    = cutlass.Int32(0)                         # clamp to any legal row: the address must be legal, but it is not read
    nbytes = cutlass.Int32(0)                         # src-size 0 -> 16 B of zeros
    if ok:
        row    = j
        nbytes = cutlass.Int32(16)
    src = thr.partition_S(mSrc[(row, None)]).iterator.toint()   # Int64
    dst = thr.partition_D(sBuf[(r,   None)]).iterator.toint()   # Int32 (flat row-major)
    cp_async_16_zfill(dst, src, nbytes)
```
寄存器预算被削减的生产者必须用「每线程一个基址 + PTX 立即数偏移」：
`"cp.async.cg.shared.global [$0+%d], [$1+%d], 16, $2;" % (dst_off, src_off)`。128 B swizzle 目的缓冲：对未 swizzle 线性视图的字节地址做一次 `dst0a = la ^ ((la >> 3) & 0x70)`，其余偏移必须是 1 KB 的倍数（要求 `ROW_TEAMS` 是 8 的倍数），这样 `swizzle(base + off) == swizzle(base) + off`。

CUDA C++ 对应物（本页自拟；CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 得 `LDGSTS.E.BYPASS.128 [R7+0x800], desc[UR10][R14.64], P0`，即带裸谓词操作数）：
```cpp
// src_bytes: 16 = 拷贝；0 = 目的 16 B 全零且不读源（src 仍须是合法地址）
__device__ __forceinline__ void cp_async_16_zfill(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
```

## 判据
- SASS：每条 `LDGSTS` 除两个带括号的地址操作数外还有一个**裸操作数**（`P#` / `!P#` 或 `R#`）；src-size 写死 16 的对照只有两个地址操作数。不要按字面匹配 `ZFILL`（当前工具链不出这个后缀）。前导 `@P#` 是「不发射」不是零填充，裸 `PT` = 被折成了 16。
- 数值：无效行夹到的行填「毒值」，smem 预填哨兵——读回 0 才对；读回毒值 = 读了源，读回哨兵 = 没发射。
- 生产者 `LDL + STL == 0`。

## 上游数字
- 寄存器定价（128 线程 `setmaxnreg.dec 72`，每线程每 body 64 个拷贝）：DSL `cute.copy(..., pred=)` 与「asm + 逐拷贝算地址」都是 `REG 168 / STACK 96 / LDL 24 / STL 24`；「基址一次 + 立即数」`LDL + STL == 0`。
- 无源读：探针的四次 launch 比值契约（`zfill_q / ctrl_q ≤ 0.5` 等，NCU L2 读 sector）通过，`PROBE PASS max_diff=0.0`。
- 条目只描述症状「有效行减半时耗时可达全有效基线的约 2×」，没有修复前后的计时。

## 陷阱
- 零填充 ≠ 谓词跳过：前者写 0，后者不碰目的。未发射的尾行（`r >= n_trips * ROW_TEAMS`）保留旧内容，消费侧要按同一 `n_trips` 截断或把容量补到 `ROW_TEAMS` 的倍数。
- 同一行的所有 lane 必须算出同一个 `ok`（只用行级量），否则一行半 0 半数据。
- 只把 `cute.copy` 换成 asm 但仍逐拷贝算地址不解决 spill；spill 在生产者侧时也不要去缩生产者的寄存器配额，先把 `LDL`/`STL` 归因到源码行。
- 条目只认证了 `16 / 0` 两档 src-size（8、4 按 ISA 合法但未认证）；`cp-size` 是立即数；两侧 16 B 对齐。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cp_async_predicated_zfill.md`（Apache-2.0）。条目的认证状态：已验证（零填充探针三项契约、寄存器定价探针四项契约均 `PROBE PASS max_diff=0.0`）。
