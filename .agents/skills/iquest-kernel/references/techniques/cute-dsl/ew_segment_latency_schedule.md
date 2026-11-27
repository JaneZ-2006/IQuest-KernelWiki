<!-- tags: elementwise, reduction, attention, any; symptoms: reg-pressure, slow-math; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# ew_segment_latency_schedule：逐元素段在等自己的依赖时，靠寄存器余量和「在途宽度」而不是源码顺序来填延迟

**适用** 每个 SMSP 只有 1–4 个活跃 warp（大寄存器预算、1 CTA/SM 的 kernel）的逐元素 / 约化段：`MUFU.*`、`LDS`、或纯 `FFMA` 串行链。warp 足够多时兄弟 warp 会替你盖住延迟，本条目不适用。
**SM90** 可用：条目的探针和数字都在 sm90 树下（吞吐与延迟档位引自 CUDA Programming Guide 的 compute capability 9.0 行）。

## 症状
在段的 SASS 上量三个数：
- `dist_med`：`MUFU.EX2`（段里没有 MUFU/LDS 时改用 `FFMA`/`FMUL`/`FADD`/`IMAD`/`LOP3`… 等固定延迟指令）到**第一个读它目的寄存器的指令**的距离中位数。
- `live_peak`：对段做一次反向 def-use 得到的活跃寄存器峰值；预算 = launch bounds 推出的每线程上限（或该角色的 `setmaxnreg.inc` 立即数），不是 `REG:`。

| `dist_med` | `live_peak` 对预算 | 含义 | 动作 |
|---|---|---|---|
| ≥ 8 | 任意 | ptxas 已经交错到位 | 段内无延迟洞可填；减 MIO 指令数或提高占用率 |
| 1–4 | 贴着预算（或 `LDL/STL > 0`） | ptxas 被寄存器逼着把链压平 | 腾出寄存器余量 |
| 1–4 | 明显低于预算且 `LDL/STL == 0` | 在途宽度不够，余量闲置 | 花余量买宽度 |

## 做法
**在源码里重排指令 / 手工分块是空操作**：ptxas 自己做 list scheduling，只重排、重命名，不改依赖图。能改的只有两样。

1. 腾余量：抬高上限或减少段内常驻值。
```python
kernel(...).launch(
    grid=[num_sm, 1, 1], block=[128, 1, 1],
    min_blocks_per_mp=3,        # 128 threads: 65536/384 -> 168 reg/thread
    smem=Storage.size_in_bytes(), stream=stream)
# min_blocks_per_mp=4 -> 128 reg/thread; =5 -> 96 reg/thread
```
（PTX 里是 `.reqntid` + `.minnctapersm`，上限 = 65536 / (block × M) 向下取整到 8。CUDA C++ 的对应写法条目未给出。）

2. 加宽：让 `W` 条互相独立的元素链同时打开，末尾只合并一次。
```python
# Counter-example: W = 1.
acc = init
for i in cutlass.range_constexpr(NELEM):
    acc = f(acc, x[i])            # step i's input depends on step i-1's output

# Example: W = k. k independent chains open at once, merged once at the end.
acc = [init for _ in range(k)]                     # Python list of SSA values
for i in cutlass.range_constexpr(NELEM // k):
    for j in cutlass.range_constexpr(k):           # these k steps are mutually independent
        acc[j] = f(acc[j], x[i * k + j])
out = reduce_pairs(acc)                            # the merge is done only once
```
需要的宽度下界 `W* ≈ ceil(每元素依赖链端到端延迟 / 该链在最紧管线上每元素占用的周期)`：一条 warp 级 `MUFU` 占 SFU 8 个周期，SFU / shared 链的 `W*` 是几十；纯固定延迟（FFMA 等，约 4 周期一跳）链的 `W*` 只有 4–8。上界 `W ≤ (预算 − 段常驻账) / 每元素在途活跃值`。每次把 `W` 翻倍并重量，`dist_med` 不再上升或 `LDL/STL`、`STACK` 变正就退回上一档。

CUDA C++ 同形写法（本页自拟，CUDA 12.8 `-arch=sm_90a` 只做了编译验证：`STACK:0`、无 `LDL/STL`）：
```cpp
float acc[4];                               // 只用编译期常量下标 -> 留在寄存器
#pragma unroll
for (int j = 0; j < 4; j++) acc[j] = 0.0f;
#pragma unroll
for (int i = 0; i < NELEM / 4; i++) {
    #pragma unroll
    for (int j = 0; j < 4; j++)             // 这 4 步互相独立
        acc[j] = acc[j] * 0.5f + p[i * 4 + j];
}
float out = (acc[0] + acc[1]) + (acc[2] + acc[3]);   // 只在末尾合并一次
```

## 判据
- 变体之间只变了顺序 / 宽度：`(FFMA+FMUL+FADD)/EX2`、`F2FP/EX2`、`LDS/EX2` 相差 ≤ 2%（无 EX2 时分母换成锚点类指令数或每线程元素数），且 `LDL == STL == 0`。
- `dist_med` 上升且寄存器没到上限。报 `dist_med` 时同时报锚点样本数：空列表 ≠ `dist_med = 0`，是「该换锚点」。
- 段时间下降（条目用 NCU 段级 `t_ns`，我们只能看端到端）。

## 上游数字
均为条目 sm90 探针，`grid == SM 数`、128 线程/CTA、每 SMSP 一个活跃 warp：
- 源码顺序：element-major 与 8 元素 stage-major 在 168 寄存器上限下都编成 `REG=147`，`MUFU.EX2 →` 首个消费者的中位距离都是 28，时间差 1.1%（噪声内）；契约 `t(CP=1)/t(CP=8) < 1.03`。上限 168/128/96：最紧一档比最松慢 ≥ 5%。
- 宽度（每线程 1024 个 `MUFU.EX2`，`W ∈ {1,4,8,32}`）：`dist_med(W=1) ≤ 4`、`dist_med(W=32) ≥ 8`，`t(W=1) / min(t(W>1)) ≥ 1.5`；`PROBE PASS max_diff=1.19209e-07`。
- 固定延迟（每线程每轮 96 步 `f = f*0.5 + c`，`W ∈ {1,4,16}`，无 MUFU / 访存 / 同步）：`t(W=1) / min(t(W=4), t(W=16)) ≥ 1.5`，指令数逐一相等。

## 陷阱
- 「加宽」不是「分块」：判据是改写后**独立链的条数**变没变；没变就只是重排，ptxas 会把它归一化掉。
- 一批互相独立的算术若都依赖同一条串行的标量 / 地址前置链，在途宽度仍是 1；看 `dists` 的分布（一小簇 1–2）而不是中位数，要加宽的是那条前置链。
- 段被切成基本块（`bar.sync`、fence、mbarrier wait、运行时分支、运行时趟数的回边）会让调度窗口在每个边界重置，`dist_med` 塌到 1–2；段需要的同步全部提到段之前，静态界全展开。
- 宽度不是越大越好：超过 `W*` 只是把活跃值推向预算上限，先压平调度、再 spill。运行时下标的寄存器数组会掉进 local memory。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ew_segment_latency_schedule.md`（Apache-2.0）。条目的认证状态：三组 GPU 探针认证通过（源码顺序 × 寄存器上限四项契约、宽度五项契约、固定延迟分支八项契约）；条目依赖的 NCU stall 分类（`short_scoreboard` / `mio_throttle` / `wait`）我们拿不到，本页只保留了 SASS 可读的判据。
