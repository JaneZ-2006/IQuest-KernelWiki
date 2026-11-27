<!-- tags: any, gather-select, reduction; symptoms: spill; sm90: yes; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# rmem_array_runtime_index_local_frame：线程私有数组一旦用运行时下标读写就整个落进局部栈帧，两种改法把 STACK 清零

**适用** 线程里有小表 `T a[K]`，按游标 `n++` 条件追加、再按 `for (it < n)` 读回（top-k 候选、命中列表、小缓冲）。
**SM90** 可用：这是 NVVM/ptxas 的放置规则，不依赖任何 sm_100 指令；但条目的读数来自 sm_100，sm_90 上要重新读 `-res-usage` 和 SASS。

## 症状
- `cuobjdump -res-usage` 里 `STACK > 0`，而 `REG` 远低于上限（探针：REG 18、STACK 40）。
- SASS 在那张小表附近出现 `STL` / `LDL`（探针：47 条 `STL`、3 条 `LDL`）。
- 放宽 `__launch_bounds__` / 提高寄存器上限后 `STACK` 完全不变——这不是寄存器压力造成的 spill，寄存器不能用运行时值寻址。

## 做法
病灶（写用运行时槽位 n，读用运行时槽位 it）：
```cpp
#define L 16
struct Rec { int a, b, c; };
Rec tab[3]; int n = 0;
for (int i = 0; i < L && n < 3; ++i) {
  int v = in[g * L + i];
  if (v > thr) { tab[n].a = i; tab[n].b = v; tab[n].c = v ^ i; ++n; }
}
int acc = 0;
for (int it = 0; it < n; ++it) acc += tab[it].a * 3 + tab[it].b * 5 + tab[it].c;
```
改法 K（标量游标，产生即消费，不建表；STACK 0、REG 14）：
```cpp
int n = 0, acc = 0;
for (int i = 0; i < L && n < 3; ++i) {
  int v = in[g * L + i];
  if (v > thr) { acc += i * 3 + v * 5 + (v ^ i); ++n; }
}
```
改法 U（保留表，但写、读两侧都完全展开到静态上界，用 guard 选槽位，使所有下标为常量；STACK 0、REG 54）：
```cpp
Rec tab[3] = {};
int n = 0;
#pragma unroll
for (int i = 0; i < L; ++i) {
  int v = in[g * L + i];
  bool take = (v > thr) && (n < 3);
#pragma unroll
  for (int s = 0; s < 3; ++s)
    if (take && s == n) { tab[s].a = i; tab[s].b = v; tab[s].c = v ^ i; }
  n += take ? 1 : 0;
}
int acc = 0;
#pragma unroll
for (int s = 0; s < 3; ++s)
  if (s < n) acc += tab[s].a * 3 + tab[s].b * 5 + tab[s].c;
```

## 判据
`cuobjdump -res-usage` 的 `STACK` 归零；`cuobjdump -sass <obj> | grep -cE 'LDL|STL'` 为 0。同时看 `REG`：改法 U 会涨（探针 18 → 54）。

## 上游数字
B200（sm_100）探针，只有静态读数：病灶 STACK 40 / REG 18 / LDL 3 / STL 47；改法 K STACK 0 / REG 14；改法 U STACK 0 / REG 54；三种写法数值逐值一致。16 个 float 全用常量下标写、只在一处用 `(tid + u) & 15` 读：STACK 0、REG 31、0 条 `LDL`/`STL`。没有计时认证（局部内存流量对整核耗时的影响未认证）。

## 陷阱
- `STACK > 0` 不等于寄存器不够：先找带运行时下标的数组，别去调寄存器上限。
- 改法 U 必须两侧都展开；只展开一侧不在条目认证范围内。代价是寄存器（表的每个字段常驻）加 guard 的谓词指令。
- 只在一处用运行时下标读的小数组不一定进栈帧（ptxas 会改成寄存器间选择）；不要凭源码形状下结论，以 `-res-usage` 和 SASS 为准。
- PTX 里有没有 `ld.local` 不是可靠判据，最终放置由 ptxas 决定。

来源：ForgeKernel `hw_kb/cuda/sm100/rmem_array_runtime_index_local_frame.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（3 条契约全部 PROBE PASS，探针未随发布提供）；局部内存流量对整核时间的影响未认证。
