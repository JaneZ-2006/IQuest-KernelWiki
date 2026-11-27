<!-- tags: launch, any; symptoms: multi-launch; sm90: yes; evidence: gain; bound: overhead; role: technique; needs: none; h20: limited -->
# pdl_griddepcontrol_launch：同一 stream 上连续两个 kernel 用 `griddepcontrol` 交接（PDL），让后一个的 launch 间隙藏进前一个的尾部

**适用** 一次调用连续 launch 两个以上 kernel，后一个读前一个写的 global 数据，且后一个本身只跑几到几十 µs。
**SM90** 可用：条目注明 `griddepcontrol` 及运行时等价 API 是 sm_90+；本地用 CUDA 12.8 对 sm_90a 编译条目的示例，SASS 出现 `PREEXIT` 和 `ACQBULK`（仅编译，未运行）。上游计时在 B200 上。

## 症状
launch 跟踪里每次调用有 ≥2 个 kernel，后一个用 `<<<>>>` 发射，两者之间有几 µs 的间隙；源码里没有 `griddepcontrol`。

## 做法
```cpp
// 生产者 A：普通 launch 即可
__global__ void kA(int* buf /*...*/) {
  // ... 计算并写 buf（global）...
  // 放在本 CTA 最后一次写「B 要读的 global 数据」之后
  asm volatile("griddepcontrol.launch_dependents;");
}
// 消费者 B：在第一次读 A 输出的 load 之前等一次
__global__ void kB(const int* buf, int* out /*...*/) {
  asm volatile("griddepcontrol.wait;" ::: "memory");   // "memory" clobber：防止编译器把读 buf 的 load 提到它前面
  out[threadIdx.x] = __ldcg(buf + threadIdx.x);
}
// host：A 用 <<<>>>，B 用 cudaLaunchKernelEx + 属性，同一个 stream
void launch(int* buf, int* out, int gridA, int gridB, cudaStream_t st) {
  kA<<<gridA, 128, 0, st>>>(buf);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(gridB);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = 0;            // B 的动态 smem 写在这里
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;                    // 设 0 即退化成普通 stream 顺序 launch，方便做 A/B 对照
  cudaError_t e = cudaLaunchKernelEx(&cfg, kB, (const int*)buf, out);   // 实参类型必须与 kB 形参逐个精确匹配
}
```
属性加在 **B（依赖方）** 的 launch 上，不是 A。运行时等价 API：`cudaTriggerProgrammaticLaunchCompletion()` / `cudaGridDependencySynchronize()`。

## 判据
`cuobjdump -sass`：A 里有一条 `PREEXIT`，B 里有一条 `ACQBULK`；没有这两个助记符就是没生效。host 是否真的传了属性在 SASS 里看不到，要靠计时 / launch 跟踪里的 kernel 间距确认（`numAttrs = 0` 做对照）。

## 上游数字
B200 探针：200 对背靠背 A→B，普通 launch 7.99 µs/对，属性 + 核尾触发 5.54 µs/对，属性 + 提前触发 5.51 µs/对（只是事实读数）。B 的 prologue 时间戳 − A 结束时间戳：普通 launch +1.9 到 3.9 µs，核尾触发 + 属性 +0.5 到 0.7 µs。整核（同类两 kernel 流程，主 kernel + 读其输出的短 kernel，三个 workload 同作业）：只给第二个 kernel 加 PDL **快 6.05%**（+5.71% / +6.93% / +5.51%，噪声 0.5–1.3%），gate 几何均值 0.051 → 0.0483 ms。

## 陷阱
- B 里漏掉 `griddepcontrol.wait` 就是数据竞争：上游负对照 18944 / 18944 个元素读到旧值。每个 kernel 只等一次，默认放在 B 入口；把 B 的准备工作挪到 wait 之前在上游整核反而慢 1.26%。
- 触发位置只决定 B 何时可被调度，不决定可见性（wait 等的是 A 整个 grid 完成且内存落定）。把触发从核尾提前在上游整核每个位置都更慢（−1.74% 到 −3.4%）：B 的 CTA 会占着寄存器 / smem / warp 槽空等。默认放在 A 最后一次 global 写之后。
- kernel 里写了指令但 host 仍用 `<<<>>>` 等于没做 PDL。A、B 必须在同一 stream 上连续 launch（中间夹别的操作的情况未测）。
- `cudaLaunchKernelEx` 是模板，`int*` 传给 `const int*` 形参要显式转换，否则模板推导报错；要检查返回值。上游用 `__ldcg` 读 A 的输出，普通 load 未测。两条指令不能出现在 `__CUDA_ARCH__ < 900` 的编译路径上。

来源：ForgeKernel `hw_kb/cuda/sm100/pdl_griddepcontrol_launch.md`（Apache-2.0）。条目的认证状态：CUDA 模式 B200 GPU 探针三条契约全部 PASS（`pdl-numeric` max_diff=0、`pdl-early-launch`、`pdl-sass`），认证的是数值、提前触发下依赖方 prologue 早于前一 kernel 结束、SASS 足迹；探针里的链式计时只是事实读数。

## H20 实测

评测机探针：空 launch 4.7 µs，同一次调用里第二次 launch 只多 1.5 µs。PDL 能藏掉的 launch 间隙上限就是这 1.5 µs 左右，只对几十微秒以下的用例有意义。PDL 本身没有在评测机上试过。 数据见 [H20 评测机实测](../../h20-probe.md)。
