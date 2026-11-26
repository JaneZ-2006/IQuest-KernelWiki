<!-- tags: gather-select, attention, reduction, any; symptoms: load-sink; sm90: yes; evidence: mixed; bound: memory; role: technique; needs: none; h20: untested -->
# post_wait_gather_single_trip：依赖等待之后的 gather，把每块的 33 个相互独立的 load 作为一批发出，只付一次内存往返

**适用** 一个 warp 每块要读一份逐 lane 的元数据（一对 f32）**和** 32 行按 lane 广播地址 gather 的数据，再做 warp 归约（`SHFL.BFLY` / `FMNMX`）+ 加权累加；典型是 PDL 的 `griddepcontrol.wait` 之后，也适用于任何「元数据 → 归约 → 数据」的两趟写法。
**SM90** 可用：只用 `ld.global.cg`、谓词执行、`shfl.sync`、`griddepcontrol`。本地用 CUDA 12.8 对 sm_90a 编译了同形状的最小核（仅编译）：32 条 `LDG` 全在第一条 `SHFL.BFLY` 之前。上游计时所用 GPU 型号条目未写明（sm100 树）。

## 症状
SASS 里第一条 `SHFL.BFLY` / `FMNMX` **之后**还有一串 `LDG`（数据行的 load 落在归约链后面）。以 SASS 为准，源码形状只是嫌疑。若数据 load 的谓词或地址本身取自归约结果，那是真依赖，必然两趟。

## 做法
```cpp
asm volatile("griddepcontrol.wait;" ::: "memory");          // 只一次，在第一次读生产者数据的 load 之前
for (int ch = 0; ch < nch; ++ch) {                          // #pragma unroll 1
  const int p = ch * 32 + lane, valid = p < n;
  const int slot = slot_of(row, p);                         // 你的地址函数（纯算术）
  const int key = valid ? slot : -1;                        // 谓词折进符号位：每行只要 1 次 shfl
  int keys[32];
  for (int i = 0; i < 32; ++i) keys[i] = __shfl_sync(0xffffffffu, key, i);   // 先把 32 个广播算进寄存器
  float buf[34];
  float2 ab = ld_v2_if(meta + slot, valid);                 // @p ld.global.cg.v2.f32，关掉的读给 0
  buf[0] = ab.x; buf[1] = ab.y;
  for (int i = 0; i < 32; ++i) buf[2 + i] = ld_f32_if(x + (size_t)keys[i] * 32 + lane, keys[i]);  // key < 0：不访存
  // 依赖令牌：第一个消费者等齐本批 34 个值；Z 是运行期为 0 的 kernel 参数
  uint32_t t = 0;
  for (int i = 0; i < 34; ++i) t ^= __float_as_uint(buf[i]);
  t &= (uint32_t)Z;
  float mx = __uint_as_float(__float_as_uint(valid ? buf[0] : -3.0e38f) | t);
  for (int o = 1; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float coef = valid ? (buf[0] - mx) * buf[1] + 1.0f : 0.0f;
  for (int i = 0; i < 32; ++i) acc += __shfl_sync(0xffffffffu, coef, i) * buf[2 + i];
}
// ld_f32_if: asm volatile("{ .reg .pred p; setp.ge.s32 p, %2, 0; mov.b32 %0, 0; @p ld.global.cg.f32 %0, [%1]; }"
//                         : "=f"(x) : "l"(addr), "r"(key));
```
`ld_v2_if` 条目只给了注释里的指令名（`@p ld.global.cg.v2.f32`），没有给完整写法。

## 判据
`cuobjdump -sass`：成批形状的全部 33 条 `LDG` 都在第一条 `SHFL.BFLY` / `FMNMX` 之前，`LDL` / `STL` 为 0。

## 上游数字
上游探针（148 CTA × 4 warp，每行 160 块，9 次中位数）：
| 表大小 | naive（两趟） | 成批 + 令牌 | 成批、无令牌 |
|---|---|---|---|
| 8 MB（驻留 L2） | 225.0 µs | 206.8 µs（naive / 成批 = 1.088） | 226.1 µs |
| 512 MB（远大于 L2） | 412.8 µs | 343.0 µs（naive / 成批 = **1.203**） | 451.9 µs |

往返越贵（数据不在 L2）收益越大；驻留 L2 时只有约 9%。这是探针核的计时，不是整核认证。

## 陷阱
- 源码顺序 ≠ 发射顺序：同一批 load 写在归约前但不加令牌，上游 SASS 里第一条 BFLY/FMNMX 前只有 5 条 `LDG`、后面 28 条（ptxas 把它们下沉了），比带令牌的还慢。可靠约束 ptxas 的只有**数据依赖**。
- 令牌里的 Z 必须是运行期 kernel 参数（常量 0 / `x*0` 会被折掉）；令牌留在整数域（位模式 OR），浮点的 `x + 0*t` 遇 inf/NaN 会污染结果。
- load 的谓词或地址不能依赖归约结果（上游 `k_naive`：第一条 BFLY 前 1 条 `LDG`，之后 32 条）。
- 用 `@p ld`（先 `mov 0`）而不是 `if`：越界 lane 的地址越界，但谓词关着就不访存。计时要让每次 launch 干足够多的活，否则量到的是 launch 开销。

来源：ForgeKernel `hw_kb/cuda/sm100/post_wait_gather_single_trip.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU 探针 `PROBE PASS`（`pdl-gather-numeric` max_diff=0、`pdl-gather-sass-batched`、`pdl-gather-one-trip-timing` 时间比 1.20338，表远大于 L2 时 naive / 成批 ≥ 1.15）。
