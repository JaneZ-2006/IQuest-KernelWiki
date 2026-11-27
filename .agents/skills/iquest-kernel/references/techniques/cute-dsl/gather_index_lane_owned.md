<!-- tags: gather-select, attention; symptoms: spill, load-sink, reg-pressure; sm90: yes; evidence: gain; bound: memory, compute; role: technique; needs: none; h20: untested -->
# gather_index_lane_owned：gather 的 N 个行下标分给 N 个 lane 各持一个，取行时用 `shfl.sync.idx` 广播

**适用** 一个 warp 要按下标 gather N 行（稀疏注意力的 top-k KV、MoE token 路由、任何 `x[idx[i]]`），下标本身来自一次 gmem load。
**SM90** 可用：只用 `shfl.sync.idx.b32`，条目在 H100 上认证。

## 症状
- producer 的地址来自 **load 结果**（不是 `bidx`/常量的仿射链），下标批量放不进 uniform 寄存器，producer 段有 `LDL/STL`。
- copy 的地址刚从内存回来就被使用（条目的工具读数 `tight-chained copies > 0`）。
- 调大批量深度后 cubin 不变（条目实测深度 4 与 16 的 sha 相同），或 spill 跳升。
- N ≤ 32 时每 lane 一行；N > 32 时每 lane 持 ⌈N/32⌉ 个。

## 做法
每个 lane 用 1 个寄存器持有自己那一行的下标（每 lane 一条 LDG），第 i 行要用时广播。条目的 DSL 写法（4.6.1 只导出 `shuffle_sync_bfly`，所以用内联 PTX）：

```python
@dsl_user_op
def shfl_idx(v, lane, *, loc=None, ip=None) -> cutlass.Int32:
    """shfl.sync.idx.b32: broadcast lane `lane`'s 32-bit value to the whole warp."""
    return cutlass.Int32(llvm.inline_asm(
        T.i32(),
        [cutlass.Int32(v).ir_value(loc=loc, ip=ip),
         cutlass.Int32(lane).ir_value(loc=loc, ip=ip)],
        "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;", "=r,r,r",
        has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

lane = tidx % 32
my_row = lane % ROWS                       # lane i owns row i's index (i < ROWS)
my_idx = mIdx[(token, col + my_row * ROW_TEAMS)] & kv_wrap   # one LDG per lane, 1 register
for i in cutlass.range_constexpr(ROWS):
    ki = shfl_idx(my_idx, i)               # row i's index: broadcast, no register batch
    cute.copy(tiled_kv,
              thr.partition_S(mKV[(ki, slab, None)]),
              thr.partition_D(sKV[(i * ROW_TEAMS + team, None, st)]))
```

CUDA C++ 对应物（不是条目原文；已用 nvcc 12.8 `-arch=sm_90a` 编译验证，SASS 出现 `SHFL.IDX`）：

```cpp
int lane = threadIdx.x & 31;
int my_idx = idx[base + (lane % ROWS)];              // one LDG per lane
for (int i = 0; i < ROWS; ++i) {
    int ki = __shfl_sync(0xffffffffu, my_idx, i);    // broadcast row i's index
    /* gather row ki */
}
```

N > 32 行时广播写作 `shfl_idx(my_idx[i // 32], i % 32)`。

## 判据
- SASS：`SHFL.IDX` 条数 == 每 stage 行数 × stage 数（条目 16×4 = 64）；producer 段 `LDG.E` 从每行一条降到每 warp 一条（68 → 8）；`LDL`/`STL` 下降（20 → 12）。
- 同一作业内 A/B 计时下降才算数。
- 地址链变成 `SHFL → LDGSTS` 紧挨着是正常的：SHFL 是寄存器操作，不是 gmem 往返；以计时和 `LDL/STL` 为准。

## 上游数字
H100、cutlass-dsl 4.6.1，gather-attention 树，四变体 × 三轮，同作业对比：

| 形式 | device ms | 备注 |
|---|---|---|
| uniform 批量深度 4（基线） | 3.394 | LDL/STL 20/20 |
| uniform 批量深度 16 | cubin 与深度 4 相同 | 深度参数无效 |
| 每 lane 一个 + `shfl.sync.idx` | 3.211（−5.4%，ratio +5.6%） | LDL/STL 12/12，三轮抖动 < 0.03% |
| gmem→smem 中转（LDG→STS→具名 barrier→LDS） | 3.530（+4.0%） | 每次 copy 前多一条 LDS（共 284 条） |

## 陷阱
1. 想靠加大 uniform 批量深度得到预取：ptxas 把批量拆回每个使用点旁一条 load，要改的是下标的持有方式。
2. 照搬参考实现的 smem 中转：在这棵树上慢 4%；别人这么写不等于该这么写，要实测定价。
3. N > 32 时不要只让前 N%32 个 lane 持下标。
4. 它只去掉**下标**的往返；条目里剩下的约 1.0 ms 自旋是 gather 数据本身的往返（64 条 LDGSTS），要靠更深的 ring / 更早发起 stage 解决。

来源：ForgeKernel `hw_kb/cutedsl/sm90/gather_index_lane_owned.md`（Apache-2.0）。条目的认证状态：✅ Verified，GPU 探针认证（H100，cutlass-dsl 4.6.1 镜像），`PROBE PASS lane delta_vs_base=5.56% gates=ok`；探针未随发布。
