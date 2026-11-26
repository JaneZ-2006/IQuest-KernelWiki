<!-- tags: gather-select, attention, gemm; symptoms: load-sink, smem-conflict; sm90: yes; evidence: mixed; bound: memory, compute; role: starter; needs: none; h20: untested -->
# cp_async：按运行时行号把整行从 gmem 异步搬进 smem（`cp.async` / `LDGSTS`），不经寄存器

**适用** 供给的行集合运行时才知道（下标数组、页表、压缩后的行号），TMA 描述符描述不了；规则块（连续 tile / 固定步长）请用 TMA。
**SM90** 可用：`cp.async` 是 sm_80 起的每线程指令；`.cg`、`.L2::256B` 都是 PTX 限定符。

## 症状
- smem 用 `sX[i] = gX[j]` 逐元素填：SASS 是 `LDG` → `STS`，搬运占住发射线程，得不到「搬运与计算重叠」。
- smem 占掉大部分 L1/smem 阵列（≥ 约 200 KB）时 `.ca` 的 `LDGSTS.E` 排队：换 `.cg`（SASS `LDGSTS.E.BYPASS`）。
- `.cg` 且一个 lane 独占一整行、16 B × 16 次走完：每条 `LDGSTS` 只用到所碰 32 B sector 的一半，L2 读 sector 翻倍。

## 做法
每线程每条指令最多 128 bit（16 B）。`THREADS_PER_ROW = ROW_BYTES / 16`，相邻 lane 合取一行；行号是运行时值，趟数是编译期常量。

CuTe DSL（条目原文节选）：
```python
op   = cpasync.CopyG2SOp()            # async: LDGSTS；.cg 用 CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL)
atom  = cute.make_copy_atom(op, cutlass.BFloat16, num_bits_per_copy=128)
tiled = cute.make_tiled_copy_tv(atom,
                                cute.make_layout(THREADS_PER_ROW),  # thr layout
                                cute.make_layout(ELEMS_PER_THREAD)) # val layout
thr  = tiled.get_slice(tidx % THREADS_PER_ROW)
team = tidx // THREADS_PER_ROW
for i in cutlass.range_constexpr(ROWS_PER_TEAM):     # pass count constexpr
    r = i * ROW_TEAMS + team                         # destination row number (dynamic)
    cute.copy(tiled,
              thr.partition_S(mSrc[(mIdx[r], None)]),
              thr.partition_D(sKV[(r, None)]))
cp_async_commit_group()
cp_async_wait_group(0)      # drain
cute.arch.fence_view_async_shared()
cute.arch.sync_threads()    # cp.async retires per thread — cross-thread visibility relies on this barrier
```
`commit_group` / `wait_group` 在 DSL 里用内联 PTX：`"cp.async.commit_group;"`、`"cp.async.wait_group %d;" % int(n)`，必须 `has_side_effects=True`。语义：`commit_group` 把**本线程**此前发出的 `cp.async` 归成一组，`wait_group N` 等到在途组数 ≤ N；多级流水 = 每级发完 commit 一次，消费前 `wait_group(stages-1)`。

CUDA C++ 对应物（本页自拟，指令串取自条目；CUDA 12.8 `-arch=sm_90a` 只做了编译验证，SASS 得 `LDGSTS.E.BYPASS.128`、`LDGSTS.E.BYPASS.LTC256B.128`、`LDGSTS.E`、`LDGDEPBAR` + `DEPBAR.LE`）：
```cpp
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// dst/src 都必须 16 B 对齐；src_bytes 填 16
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}   // 加 L2 预取宽度：cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;
__device__ __forceinline__ void cp_async_ca_4b(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit_group() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
```

## 判据
`cuobjdump -sass | grep -c LDGSTS` > 0（数值正确不代表机制生效，标量回退结果完全一样）。`.cg` → `LDGSTS.E.BYPASS.128`；`.ca` → 裸 `LDGSTS.E`（16 B 的 `.ca` 也没有 `.BYPASS`）；`.L2::256B` → 多一个 `.LTC256B`。smem 先填数据域之外的哨兵值，读回哨兵 = 数据没到。

## 上游数字
- `.ca` → `.cg`：213 KB smem 的按行 gather kernel 上值 22% 设备时间；握手 stall 仍占主导的同族树上只约 4%。
- `.L2::256B`：刚开 `.cg` 的树上 +0.5%（噪声内）；另一棵树与 spin wait 捆绑 2.0927 → 2.0757 ms（−0.81%），拆不开。
- 同组混入 4 B `.ca` 标量：两次 +0.38%、+1.11%（都捆绑其它改动），只认证了足迹合法。
- lane→行映射改成 16 个 lane 合取一行（256 B 行宽）：L2 读 sector 0.58×，NCU 时钟 +17%，落地 KEEP −13.7%。
以上均为上游各自的树和硬件，未在 H20 上测。

## 陷阱
- `cp.async` 是每线程指令：绝不能包在 `elect_one` / `if tidx == 0` 里，否则一行只有 1/64 是真数据。
- `wait_group` 只保证本线程的拷贝到了；别的线程的要靠 `sync_threads()`（漏了的症状是「按线程块状错」）。消费者是 WGMMA 时还要 `fence_view_async_shared()`，漏了不报错、结果是 0/垃圾。
- 两侧 16 B 对齐是硬要求（`ROW_BYTES % 16 == 0`、gmem 基址 16 B 对齐）；`.cg` 的 cp-size 只能是 16，4/8 B 只能 `.ca`。
- DSL：`range_constexpr` 只能写在直接带 `@cute.kernel`/`@cute.jit` 的函数体里；`partition_S`/`partition_D` 必须来自同一个 `get_slice`，否则静默搬错位置。

来源：ForgeKernel `hw_kb/cutedsl/sm90/cp_async.md`（Apache-2.0）。条目的认证状态：按行 gather（平坦 row-major 目的）、cache 限定符、lane→行映射均为 GPU 探针认证；swizzle 目的缓冲为推断（[INFERRED]）；`.L2::256B` 与混合 cache 模式只有捆绑读数。
