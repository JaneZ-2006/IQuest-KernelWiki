<!-- tags: gather-select, attention; symptoms: load-sink; sm90: yes; evidence: neutral; bound: memory; role: diagnostic; needs: none; h20: untested -->
# gather_index_prefetch：先成批读下标、再连续发起各行的取数，避免每行都等自己的下标往返

**适用** gather 型供给流 `x[idx[i]]`：下标数组要先从 gmem 读出才知道取哪一行（top-k KV、token 路由、ISA indexer 之类）。
**SM90** 可用：只涉及 `ld.global` 与 `cp.async` 的发射组织，与架构特有指令无关。

## 症状
- SASS：取数指令是单发形式——`LDGSTS`（或逐行 copy）与地址运算一条一条交错（`LD STS LD STS ...`，各成一簇），而不是成批突发；行地址的依赖链回溯到紧挨着之前发出的一条 gmem 寄存器 load。
- 读的字节数完全正常（串行链一个字节都没多读），慢只慢在暴露的延迟上。
- 条目的 NCU 三联征（我们拿不到）：`stall_long_sb` 远高于参考、`tensor_pct` 低、`stall_barrier` 与 DRAM 字节在带内。

## 做法
串行形式每行的关键路径 = `LDG idx[i]`（往返数百周期）→ 地址运算 → `LDGSTS row i`，n 行吃 n 次暴露延迟。解耦：
1. 一批行的下标先一次性（向量化/展开）读进寄存器，整批只付一次往返延迟；
2. 发第 i 行的取数时，第 i+1..i+k 行的下标已在途或已到；
3. 下标是 warp 不变量时可放 uniform 寄存器，不占每线程预算；
4. 无效行（哨兵下标）用谓词处理，不破坏成批形式（见 `gather_index_prefetch_predicated`）。

```python
# Anti-pattern (serial chain): each row waits for its own index
for i in cutlass.range_constexpr(ROWS):
    r = mIdx[base + i]                 # LDG round trip ~hundreds of cycles
    copy_row(tma_or_cpasync, src_row=r, dst_slot=i)   # stalled behind the previous row

# This entry's form: batched prefetch + cross-row decoupling
idxs = []
for i in cutlass.range_constexpr(ROWS):     # issue the whole batch of indices first
    idxs.append(mIdx[base + i])             # loads are mutually independent, overlap in flight
for i in cutlass.range_constexpr(ROWS):     # issue fetches back to back once they arrive
    copy_row(tma_or_cpasync, src_row=idxs[i], dst_slot=i)
```

`ROWS` 是批量深度；更深的形式把两个循环软件流水成「预取第 j+1 批 ‖ 发起第 j 批」。CUDA C++ 里同样是两个循环的源码结构（条目没有给 C++ 原文）。批量深度的定价：k × 下标宽度个寄存器换掉 (n−1) 次暴露延迟。

## 判据
- `cuobjdump -sass`：下标的 `LDG` 聚在循环体顶部，其后 `LDGSTS` 连续发出；不再是 `LD STS` 交错。
- 字节数不是判据；计时 A/B 才是。

## 上游数字
- 串行形式实测 `stall_long_sb` 为参考的 12.7×（8.91 对 0.7），barrier/字节/spill 都在带内，tensor 31%（NCU 读数）。
- 睡眠量子 A/B（`timeout_ns` 10ms→2µs）device 4.0642→4.0634 ms（−0.0%），排除了等待形式本身，定位到发射组织。
- 本条目自身没有给出改写后的加速数字（加速数字见 `gather_index_prefetch_predicated`、`gather_index_lane_owned`）。

## 陷阱
1. 编译器不会替你解耦：源码里是逐行 `idx→copy` 依赖链时，调度器只能在单行内重排，跨行解耦必须写进源码结构。
2. 批量深度受寄存器预算限制；下标带 lane 分量时落在普通寄存器堆，选深度前先计入预算。
3. 与交接协议正交：barrier 在带内而 producer 自己是慢源时修的才是这里。

来源：ForgeKernel `hw_kb/cutedsl/sm90/gather_index_prefetch.md`（Apache-2.0）。条目的认证状态：判据为 GPU 实测（内部三探针系列 + A/B）；条目未注明 DSL 版本，示例骨架的逐行 gather 认证路径在其 `cp_async` 条目。
