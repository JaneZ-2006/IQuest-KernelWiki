# IQuest Kernel Competition 赛制与 FAQ

2026-11-27（北京时间）核对官方赛制和 FAQ。正式题面及赛前新公告决定具体接口、语义、容差和版本。当前摘要采用 FAQ 后续条款中明确的 100 次总上限和单次调用计时口径。遇到官方材料冲突，通过官方答疑核对。 [赛制 §3–4][rules] · [FAQ 42、64、72][faq]

## 提交、赛程与复核

- 线上初赛为 **2026-11-29 10:00 至 18:00，UTC+8**。正式计分要求服务器在 `[10:00, 18:00)` 接收并记录 Submit。已记录的任务可以在截止后完成评测。正式平台通过网页提交并实时更新榜单。 [赛制 §1、§3.2][rules] · [FAQ 23、34–35][faq] · [比赛平台][platform]
- 全队用队长现有的 GitHub 账号进行 Run、Submit 和计分。Run 用于样例检查，Submit 运行完整正确性与性能评测。Run 和 Submit 共享 **一个并发名额**，排队也占用。遇到 `EVALUATION_IN_PROGRESS`，等待当前任务完成或失败。状态长时间卡住时记录提交号、时间和错误并联系官方。 [赛制 §3.1–3.2][rules] · [FAQ 7、9–11、27][faq]
- **五题合计 100 次 Submit**。进入评测队列即计次，编译失败、运行失败等无分提交也计次。FAQ 对 Run 是否扣减该总额度未单独说明。提交源码上限为 **524,288 个 JavaScript 字符串单元**，纯 ASCII 约为 512 KiB。 [赛制 §3.2][rules] · [FAQ 10、37–38、64、72][faq]
- 允许 AI 辅助方案、代码、调试与优化。队伍对代码正确性、语义、依赖和第三方许可负责，并独立参赛。晋级队伍须配合复核计分代码及第三方来源。AI 聊天记录和公开源码均为非必需。线上 `ACCEPTED` 后仍可能复核实现范围、融合要求与违规行为。赛事题目、数据、演示代码及规则材料的传播受官方限制。 [赛制 §2–4][rules] · [FAQ 5、15、25、33、49–51 及诚信守则][faq]

## 评测镜像与代码约束

| 项目 | 初赛已公布配置 |
| --- | --- |
| GPU | 评测期间独占单张 NVIDIA H20，Hopper，96 GB HBM3 |
| CUDA C++ | CUDA 13.0，C++20，`sm_90a` |
| Triton | 3.4.0 |
| CuTe DSL / CUTLASS | 4.3.5 |
| 测量资源 | 平台提供逐用例耗时，不开放 Profile 接口，也不提供调试 GPU。允许自行租赁同型号 GPU，成绩以平台为准 |

镜像完整依赖、PyTorch 和 driver 版本以及评测核心和显存目标锁频值未在上述答复中给出具体值。FAQ 公布的编译命令如下，其中没有 `--use_fast_math`。 [FAQ 41、45–48、62、65、67–68][faq]

```sh
nvcc -std=c++20 -O2 -Xcompiler -fPIC -arch=compute_90a -code=sm_90a -shared -o evaluation.so solution.cu -lcublas
```

- 按编辑器提供的入口签名和正式题面提交。排序、选择和 Top-k 需自行实现。全局禁用项包括 `tl.sort`、`tl.topk`、`torch.sort`、`torch.topk`、Thrust、`std::sort`、`std::stable_sort`、`qsort`。Python 提交禁止调用 PyTorch 算子代算，Triton 也禁止用 CuPy 代算。评测实现须遵守动态执行、文件、网络和外部进程限制。 [赛制 §3.2–3.3][rules] · [FAQ 12–15][faq]
- CUDA 头文件按 `#include <头文件名>` 写法和下表核对。FAQ 明确 `math_constants.h` 和 `cublasLt.h` 未列入，取无穷大可用 `<math.h>` 的 `INFINITY`。编译器链接 `-lcublas`，FAQ 对直接使用现成 cuBLAS 算子给出的原则仍是不支持。 [FAQ 67、74][faq]

| CUDA C++ 头文件类别 | 白名单 |
| --- | --- |
| CUDA 与 cuBLAS | `cuda.h`, `cuda_runtime.h`, `cuda_runtime_api.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cuda_pipeline.h`, `cooperative_groups.h`, `cublas_v2.h`, `device_launch_parameters.h`, `mma.h`, `vector_types.h`, `vector_functions.h` |
| C 标准库 | `stdint.h`, `stddef.h`, `stdlib.h`, `stdio.h`, `string.h`, `math.h`, `limits.h`, `float.h`, `assert.h`, `inttypes.h`, `stdbool.h` |
| C++ 标准库 | `algorithm`, `array`, `bit`, `cassert`, `cfloat`, `cinttypes`, `climits`, `cmath`, `cstddef`, `cstdint`, `cstdio`, `cstdlib`, `cstring`, `functional`, `initializer_list`, `limits`, `numeric`, `tuple`, `type_traits`, `utility`, `vector` |

- Triton 的允许导入包括 `triton`、`numpy`、`math`、`typing`、`functools`、`itertools`、`collections`、`operator`、`dataclasses`、`enum`。CuTe DSL 另可导入 `cutlass`（含 `cutlass.cute`）。正式赛允许设备端 `asm volatile`、`tl.inline_asm_elementwise` 和 CuTe DSL 内联 PTX。指令须受 H20 与镜像工具链支持，并符合题面。 [FAQ 74][faq]

## 性能评测与输入复用

| 项目 | 正式口径 |
| --- | --- |
| 采样 | 每个性能用例独立测量。预热后串行采集 **100 个样本**，按用例取中位数 |
| 每次样本的准备 | 刷新输入 → 预填输出 → **清 L2** → 开始 CUDA Event 计时 |
| CUDA Event 区间内 | 单次 `solution` 调用的设备侧时间跨度，覆盖调用发起的全部 GPU 工作，包括 kernel、索引与元数据处理、workspace 初始化及读写、输出写回和 Event 区间内因同步造成的等待 |
| CUDA Event 区间外 | 排队、编译、预热、评测器输入刷新、输出预分配和预填、清 L2、正确性校验 |
| 可跨调用复用 | workspace 的存储，以及与设备输入内容无关的信息 |
| 每次都要生成 | 依赖当次设备输入的结果、中间数据或调度信息，包括字段碰巧相同时的情形。历史输入统计量也属于输入派生信息 |

FAQ §19 的早期端到端说法由 §42 的 CUDA Event 口径细化。性能决策以逐用例中位数为单位。FAQ 不推荐自定义 CUDA stream，本地复现按每轮清 L2 的条件比较。 [FAQ 19、28、30、41–44、61、63、66][faq]

## 正确性与 shape 特化

- 题面提供参考语义、输出类型、误差口径及严格条件。评测先把高精度参考按接口转换为规定的输出类型，再按各题标准比较并单独检查严格条件。正式题面随开赛发布具体容差。 [赛制 §3.1、§3.4][rules] · [FAQ 56–57、69–70][faq]
- 允许根据当次的实际 shape 选择 kernel、分块或调度。题面公开性能用例尺寸，评测会使用随机输入并覆盖其他正确性用例。所有路径都须计算当次结果并符合正式题面。 [FAQ 42、61、63、71][faq]

## 计分与晋级

每题得分为 `round_4(base_points * mean(min(T_ref[i] / T_sol[i], 1.5)))`。每个用例单独封顶。开赛时冻结标程、基线与配置。通过完整正确性检查且合规的提交才计分，每题取最高有效分。五题最高有效分相加，前 16 队晋级。总分相同时按首次达到该分的服务器接收时间排序，计入复核后有效的提交。 [赛制 §3.4–3.6][rules] · [FAQ 21、24、73][faq]

| 赛制预告题目 | 基础分 | 上限 |
| --- | ---: | ---: |
| SwiGLU backward | 1000 | 1500 |
| Sink attention | 1000 | 1500 |
| Batch-invariant GQA | 1000 | 1500 |
| ISA indexer | 1500 | 2250 |
| FP8 MoE | 1500 | 2250 |
| 合计 | 6000 | 9000 |

## 报名、决赛与答疑

- 在校本科、硕士、博士可参赛，队伍 1–3 人，每位队员单独报名。报名与名单锁定为 11 月 27 日 18:00，晋级名单计划 12 月 1 日公布，线下决赛计划 12 月 13 日。 [赛制 §1][rules] · [FAQ 1–7][faq]
- 决赛是单机多卡场景。FAQ 预告在 1,200 秒内为固定版本 IQuest-Q1 构建推理引擎并答 MATH-500，按贪心选取模型当前最高概率 token。细则在初赛后公布。 [FAQ 26、36、65][faq]
- 官方答疑邮箱为 `hackathon@ubiquant.com`。异常反馈建议包含题目、提交号、发生时间和错误信息。技术故障经主办方确认后可按原代码和原接收时间重评。成绩申诉窗口为初步结果公布后 24 小时。 [赛制 §3.4、§4][rules] · [FAQ 16、22][faq]

[rules]: https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink
[faq]: https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink
[platform]: https://competition.iquestlab.com/
