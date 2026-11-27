<!-- kind: constraint; trust: rule; scope: 计分、计时口径、提交限制、允许与禁止的做法（要点，全文见 rules/） -->
# 初赛规则与 FAQ 要点

要点按 2026-11-27 的 FAQ（1–78 条）更新。全文：[赛制 + FAQ 1–36 原文](rules/rules-and-faq-1-36.md)、[FAQ 1–78 逐条](rules/faq-1-78-2026-11-27.md)。
两者冲突时以较新的逐条版为准；官方原文见 [FAQ](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog) · [赛制](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT)。

## 赛程与提交

- 正式初赛 11 月 29 日（周日）10:00–18:00，五道题。18:00 前服务器成功接收的 Submit 截止后评完也计分。
- **Submit 上限 100 次，五题合计**；进入评测队列即计次，编译错误、运行错误也算。Run 只跑样例、不计次。
- 队长的一个 GitHub 账号，同时只有一个评测名额（Run、Submit 和排队中的任务共用），平台暂不支持中止。只有网页提交入口。
- 评测 GPU：独占单张 H20 96 GB HBM3。工具链 CUDA 13.0、CUDA C++、Triton 3.4.0、CuTe DSL 4.3.5。不开放 Profile，也不提供调试 GPU。

## 计时（FAQ 42、19、28）

- 每个性能用例预热后串行测 **100 次取中位数**。每次的顺序：**刷新输入（新随机数据）→ 预填输出 → 写入式清理 L2（留下脏行，FAQ 78 称有意如此）→ CUDA Event 计时**。
  所以计时开始时输入、输出都是冷的，L2 里全是脏行。
- 计时区间是一次 `solution()` 调用的 device 侧 Event 跨度：它发起的所有 GPU 工作都算（kernel、索引 / 元数据处理、临时缓冲初始化、写回输出），
  调用内的同步让 GPU 在区间内等待也算。排队、编译、预热、评测器的输入刷新 / 输出预分配 / L2 清理 / 正确性验证不计时。
- 不推荐自定义 CUDA stream。

## 计分（FAQ 77、赛制 3.4–3.6）

- `Score = round((S/n) × Σ_j min(1.5, B_j / R_j), 4)`：每个用例单独算加速比、封顶 1.5、等权。网站上按总耗时算的公式已过时。
- 每题取最高**有效**提交；五题相加。基础分三题 1000、两题 1500，满分 9000。前 16 名晋级，同分按首次达到该分的提交的服务器接收时间排序。

| 题名 | 基础分 | 单题上限 |
| --- | ---: | ---: |
| SwiGLU backward | 1000 | 1500 |
| Sink attention | 1000 | 1500 |
| Batch-invariant GQA | 1000 | 1500 |
| ISA indexer | 1500 | 2250 |
| FP8 MoE | 1500 | 2250 |

## 允许与禁止

- **允许**：按 shape 选 kernel / 分块 / 调度（每条路径都要基于当次输入计算）；内联 PTX（`asm volatile`、Triton `tl.inline_asm_elementwise`、CuTe DSL 内联 PTX）；
  **L2 cache hint、持久化 L2 预留、访问策略窗口**（FAQ 75 / 78，评测器目前不清持久化 L2）；跨调用复用 workspace 存储和与输入数据无关的信息。
- **禁止**：跨调用复用输出或由输入内容派生的结果；预存答案、绕过或篡改评测；Thrust、`std::sort`、`std::stable_sort`、`qsort`、`tl.sort`、`tl.topk`
  （正则检查，注释里出现也算）；Python 提交用 PyTorch 算子代算、Triton 提交用 CuPy 代算；原则上不能直接用 cuBLAS 实现赛题（虽然编译时链接了 `-lcublas`）。
- 编译命令（FAQ 67）：`nvcc -std=c++20 -O2 -Xcompiler -fPIC -arch=compute_90a -code=sm_90a -shared -o evaluation.so solution.cu -lcublas`，没有 `--use_fast_math`。
- 允许的头文件（FAQ 74）：CUDA `cuda.h` `cuda_runtime.h` `cuda_runtime_api.h` `cuda_fp16.h` `cuda_bf16.h` `cuda_fp8.h` `cuda_pipeline.h` `cooperative_groups.h`
  `cublas_v2.h` `device_launch_parameters.h` `mma.h` `vector_types.h` `vector_functions.h`；C 标准库 `stdint.h` `stddef.h` `stdlib.h` `stdio.h` `string.h` `math.h`
  `limits.h` `float.h` `assert.h` `inttypes.h` `stdbool.h`；C++ `algorithm` `array` `bit` `cassert` `cfloat` `cinttypes` `climits` `cmath` `cstddef` `cstdint` `cstdio`
  `cstdlib` `cstring` `functional` `initializer_list` `limits` `numeric` `tuple` `type_traits` `utility` `vector`。不在名单内：`math_constants.h`（用 `INFINITY`）、`cublasLt.h`。
  **注意**：`<vector>` 在名单里，但模拟赛中带 `<vector>` 的提交被拒过，没有重新确认前不要用。Python 导入：Triton 可用 `triton numpy math typing functools itertools
  collections operator dataclasses enum`，CuTe DSL 另加 `cutlass`（实测还不能用 `getattr` / `hasattr`）。
- **hack 的定义（FAQ 49）**：取得预存答案后直接返回、跳过题目所需计算、绕过正常评测流程。代码在赛后检查（FAQ 50–51），初赛、决赛都复核。
- **不能用此前输入的统计量预测当前计算（FAQ 61）**：只允许缓存与输入数据无关的信息。
- **容限（FAQ 69–70）**：先算高精度参考、转成规定输出类型，再按数值范围、舍入和量化误差定比较方式与容限；另有必须严格满足的条件。随题面公布。
- **性能用例与正确性用例（FAQ 63、71）**：题面列出性能用例的规模，数值评测时随机生成；另有不公开的正确性用例。
- 缓存提示（FAQ 75–76）：明确允许 `createpolicy` / `evict_last` 等提示；FAQ 76 的提问者报告 triplet-margin 把 `__ldg` 改成 `__ldcs` 后 74.4 → 67.3 µs（与我们的读提示结论一致），主办方认可这是常规优化。
- 允许用 AI；无需交聊天记录或公开源码，晋级队伍要配合审核计分代码和第三方来源。初步成绩公布后有 24 小时申诉期。
