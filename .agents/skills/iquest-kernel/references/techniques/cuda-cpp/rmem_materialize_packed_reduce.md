<!-- tags: reduction, attention; symptoms: none; sm90: partial; evidence: static; bound: compute; role: technique; needs: none; h20: untested -->
# rmem_materialize_packed_reduce：线程内对寄存器里的一行做求和/取最大时，哪些手工改写有用、哪些是空操作

**适用** 一个线程在寄存器里持有一整行 fp32（上游 `FFMA` 的输出），要在线程内约化成一个和或一个最大值（softmax 的行最大、范数的平方和）。
**SM90** 仅部分可用：求和用的 `add.rn.f32x2`（SASS `FADD2`）是 Blackwell 的打包 f32x2 算术，**sm_90 上不能用**；`FMNMX3`（三输入最大）是条目在 sm_100a 上的读数。可带走的只有：最大值就写普通 `fmaxf` 链、「先拷进新数组」是空操作、多链求和会改变加法顺序。

## 症状
- SASS 里线程内长串 `FADD`（一行求和占了大部分 FP 发射）。
- 想手写三输入 max 或想「先把一行拷到新局部数组再约化」来整理寄存器——先别做，见下。

## 做法
最大值：直接写二输入 `fmaxf` 链，不要手写 PTX 三输入 `max.f32`，也不必为了凑三元组拆多链。
```cpp
#define E 128
__device__ __forceinline__ float row_max4(const float (&v)[E]) {
  float a[4] = {v[0], v[1], v[2], v[3]};
#pragma unroll
  for (int i = 4; i < E; ++i) a[i % 4] = fmaxf(a[i % 4], v[i]);
  return fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
}
```
求和：条目的四链打包写法（`mov.b64 %0, {%1, %2};` 打包 + `add.rn.f32x2`）在 sm_90 上不适用，这里不抄。sm_90 上只能用标量多链 `FADD`；条目里标量 4 链并不比串行少指令（见上游数字），它只缩短依赖链。

## 判据
`cuobjdump -sass`：最大值段应是 `FMNMX`（sm_100a 上是 `FMNMX3`），不应是 `FSETP` + `FSEL`。本地用 CUDA 12.8 `-arch=sm_90a` 仅编译复核过一个 16 元素 `fmaxf` 链：15 条 `FMNMX`、0 条 `FMNMX3`——即 sm_90 上没有三输入融合，每个元素一条 `FMNMX`。

## 上游数字
B200（sm_100a）探针，128 元素，只有 SASS 与数值，**没有计时认证**：
- 求和：标量串行全核 312 条指令（128 `FADD`）；标量 4 链 320 条（131 `FADD`）；打包 4 链 248 条（63 `FADD2` + 1 `FADD`，0 `MOV`）。
- 相对 fp64 的误差：串行 6.2e-7、标量 4 链 2.2e-7、打包 1.6e-7。
- 「先 `m[i] = v[i]` 再约化」对比直接约化：SASS 操作码序列完全相同（248 = 248，`MOV` 0 = 0）。
- 最大值：4 链 `fmaxf` → 62 `FMNMX3` + 3 `FMNMX`；单累加器串行链 → 63 `FMNMX3` + 1 `FMNMX`；手写三输入 `max.f32` 共 66 条 max 指令，对 `fmaxf` 的 65 条，无收益。

## 陷阱
- 多链求和改变加法顺序，与串行和不按位一致；评测要求与某个固定顺序按位一致时不要换。
- NaN 语义：`fmaxf` / `max.f32` 返回非 NaN 的那个操作数，`torch.maximum` 传播 NaN；比较的输入里不能有 NaN，或单独处理。
- 「拷进新数组对齐寄存器对」不改变任何 SASS，不要加这一步。
- 不要把 sm_100 的指令数（`FADD2`、`FMNMX3`）当作 sm_90 的预期。

来源：ForgeKernel `hw_kb/cuda/sm100/rmem_materialize_packed_reduce.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（5 条契约全部 PROBE PASS，探针未随发布提供），覆盖数值与 SASS 形状；约化段对整核时间的影响未认证（探针不计时）。
