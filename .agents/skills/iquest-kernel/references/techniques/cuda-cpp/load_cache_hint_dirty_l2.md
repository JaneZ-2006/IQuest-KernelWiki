<!-- tags: reduction, elementwise, attention, gemm, any; symptoms: load-loop; sm90: yes; evidence: gain; bound: memory; role: technique; needs: none; h20: confirmed -->
# load_cache_hint_dirty_l2：读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写

**适用** 内存受限、读多于写的 kernel（归约、loss、范数、attention / GEMM 的输入装载以外的纯读路径），单次调用读 ≥ 约 20 MB。
**SM90** 可用（PTX 的缓存淘汰优先级提示，sm_70 起）。评测机 H20 实测并经比赛平台提交验证。

## 症状
- 只读或读为主的 kernel 达不到 3.5 TB/s，停在 2.5–2.75 TB/s，换 block 形状、展开数、`__ldg`、`cp.async`、TMA 都没有变化。
- 原因：评测机每次计时前写 160 MB 冲刷缓冲，L2（60 MB）里全是脏行；普通 load 每读进一行，L2 要淘汰并回写一行脏数据，读和回写抢同一条总线。

## 做法
```cpp
__device__ __forceinline__ float4 ld4(const float4* p) {
    float4 v;
    asm volatile("ld.global.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}
// 用法：把 src[i] 换成 ld4(src + i)。其它类型把 .v4.f32 换成对应的向量 / 标量类型。
```
等效的两种写法（实测同速）：`ld.global.L1::evict_first...`；或 L2 策略
`createpolicy.fractional.L2::evict_first.b64 pol, 1.0;` 之后 `ld.global.L2::cache_hint.v4.f32 {...}, [p], pol;`。

## 判据
- SASS 里 load 变成 `LDG.E.NA.128`（`evict_first` 是 `LDG.E.EF.128`）。普通 load 是 `LDG.E.128`，`__ldg` 是 `LDG.E.128.CONSTANT`。

## H20 实测（2026-11-27）
| 只读，T=128、每线程 2 个 float4 | 50.3 MB | 12.6 MB |
|---|---|---|
| 普通 load，评测状态（L2 脏） | 24.4 µs | 10.3 µs |
| `L1::no_allocate` / `L1::evict_first` / L2 `evict_first` | 20.8–21.0 µs | 10.2 µs |
| 普通 load，L2 干净（参考上限） | 18.3 µs | 8.6 µs |
| `L2 evict_last` | 26.9 µs | — |

- triplet-margin 全部 load 换成 `ld4` 后比赛平台 78.3 → 71.5 µs（两个 50 MB 用例各快约 3 µs，25 MB 用例快 1 µs，小用例不变）。
- 读写各半的逐元素题（threshold，33 MB 读 + 33 MB 写）只有 1–2%；写指令的三种提示（`L1::no_allocate`、L2 `evict_first` / `evict_last`）合计也在 ±1% 内，
  例外是 1920×1080（16 MB）上 `st` 带 L2 `evict_last` 快 9%，没有提交验证。
- 计算受限、且同一块数据被多个 block 重复读的 kernel 不要用：upper-trig-matmul 的装载阶段加上后慢 0.7%。

## 陷阱
- 一条 `ld` 只能带一个淘汰优先级：`L1::...` 和 `L2::evict_*` 不能同时写（ptxas 报 `Multiple cache eviction priority modifiers`），L2 的要走 `cache_hint` + 策略寄存器。
- **不要用 `discard.global.L2` 代替**：对输出行没有效果，对输入行会丢数据（输入还在 L2 里没回写时，读回来的值变了）。
- CuTe DSL 4.3.5 里怎么发出这个提示没有查过。

## 来源
本仓库 `agent/probe/examples/dirty_l2_reads.cu`、`dirty_l2_hints.cu`，`problems/triplet-margin/best.cu`。
