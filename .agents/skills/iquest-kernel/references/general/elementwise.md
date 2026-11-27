<!-- kind: operator-guide; trust: mixed; scope: 逐元素算子 -->
# 逐元素映射

关键词 `activation` `ELU` `GELU` `sigmoid` `float4` `bandwidth plateau` `MUFU`

适用题：elu、gelu、hard-sigmoid、leaky-relu、relu、selu、sigmoid、soft-plus、swish、tanh、threshold、matrix-scalar、vector-addition、grayscale。尺寸见 [题库速查](problem-bank.md)。

## 先判断还有没有空间

一读一写的 fp32 逐元素题每元素搬 8 字节。按评测机实测的读写平台 3.5 TB/s，下限是 `8 × 元素数 / 3.5e12` 秒：8192×8192 约 153 µs，激活函数五档尺寸合计约 393 µs。

模拟赛 ELU 的实测（评测机，2026-11-20）：
- 基线 478.5 µs，最好的提交 446.8 µs。kernel 内用 cudaEvent 自测约 411 µs，评测时间比自测多出每用例 5–8 µs。
- 在评测机上扫了约 20 种 block 形状和展开深度，全部落在同一个带宽平台。同一份代码三次提交是 446.8 / 460.4 / 452.4 µs，噪声比剩余的差距大。
- 结论：这类题一旦到平台就没有算法空间，得分上限约为基线的 1.07 倍，不值得继续花轮次。

所以流程是：先算下限，再测一次朴素的 `float4` 版本离下限多远，差距在噪声内就停。

## 到达平台的写法

| 要点 | 做法 | 依据 |
| --- | --- | --- |
| 访存宽度 | 把指针 reinterpret 成 `float4`，每线程每次 16 字节，尾部不足 4 个元素单独处理。SM90 没有 256-bit 访存 | [SM90 机制速查](../sm90-mechanisms.md) |
| block 形态 | 一次性小 block：每个 block 处理一段连续的几百个 `float4` 后退出，grid 按数据量取。比少量常驻 block 跨步扫全数组快约 15% | 评测机实测，原因未定位 |
| 展开 | 每线程先发出 2 组以上的 load，再计算和写回，让多个 load 同时在途 | 评测机实测；小用例受 load 延迟限制 |
| launch | 一次 launch，`solution()` 里不做同步、分配和主机侧循环 | 逐用例计分，固定开销全额计入 |
| 数学函数 | 与参考实现的舍入对齐后再选 `expf` 或 `__expf`。内存受限时两者耗时无差别，选误差小的 | ELU 的最优提交用 `fmaf(alpha, expf(x), -alpha)` |

## 哪些激活函数可能变成计算受限

超越函数在 SASS 里是 `MUFU`，按 CUDA 编程指南的吞吐表属于每 SM 每周期 16 个结果的一档，`FFMA` 是 128 个。H20 有 78 个 SM，按 2 GHz 量级估算约 2.5e12 次 MUFU 每秒；内存受限时每秒约 4.4e11 个元素。所以每元素 1 到 3 次 MUFU（sigmoid、tanh、ELU、swish、soft-plus）仍是内存受限，GELU 的 `erf` 展开后指令更多，值得看一眼 SASS 里的 MUFU 和除法条数。这是估算，时钟频率未在评测机上测过，主办方还会锁频。

- 只在需要的分支上算超越函数没有用：warp 内分支两边都会执行。写成无分支的选择（三元表达式，得到 `FSEL`）。
- 除法 `div.rn.f32` 会展开成 `MUFU.RCP` 加牛顿迭代加慢路径跳转，能改成乘常数就改。
- hard-sigmoid、relu、leaky-relu、threshold 没有超越函数，纯内存受限。

## 正确性

- 容差在 1e-4 / 1e-5 量级，`__expf` 这类快速数学函数通常在容差内，但先在边界值上确认：大正负值、0 附近、分段点（hard-sigmoid 的 ±3、ELU 的 0）。
- 输入每次调用都是新的随机数，不能缓存结果。规则禁止利用容差做近似或抽样。
- threshold、histogram 是精确比较。
