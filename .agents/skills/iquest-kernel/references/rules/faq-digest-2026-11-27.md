<!-- kind: constraint; trust: rule; scope: FAQ 1–78 摘要（2026-11-27 核对）：计时顺序、持久化 L2、头文件、编译命令、提交次数 -->
> 队员整理的官方 FAQ 摘要（不是逐字原文），仅限本期赛事队内使用。

# 九坤投资大模型性能优化挑战赛 FAQ

核对日期：2026 年 11 月 27 日。时间均为北京时间。

[飞书 FAQ](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog) · [官方赛制介绍](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT) · [比赛平台](https://competition.iquestlab.com)

## 初赛前需要确认的事项

| 事项 | 当前口径 |
| --- | --- |
| 正式初赛 | 11 月 29 日（周日）10:00–18:00，共 5 道算子优化题 |
| 提交次数 | 正式初赛的 Submit 上限维持 100 次，五题合计。提交进入评测队列即计次，编译错误、运行错误也计次 |
| 账号和并发 | 队长现有的 GitHub 账号，单队同时最多一个评测任务。Run、Submit 和待 GPU 的任务共用这个并发名额 |
| 评测 GPU | 初赛独占单张 Hopper H20 96 GB HBM3，任务结束后释放。决赛使用单机多卡 |
| 单题计分 | 每个性能用例分别按加速比计算并封顶 1.5 倍，等权汇总后保留 4 位小数 |
| 计时与 L2 | 预热后逐用例测 100 次，取中位数。每次先刷新输入、预填输出、再清理 L2，接着用 CUDA Event 计时 |
| Profiling | 平台不开放 Profile 接口，也不提供调试 GPU。选手可以自行租用同型号 H20 |

## 赛程、报名与参赛资格（FAQ 1–8、53–55）

| 阶段 | 时间 |
| --- | --- |
| 报名截止与成员名单锁定 | 11 月 27 日 18:00 |
| 模拟赛题体验 | 11 月 16 日至 27 日。每场通常为当天 10:00 至次日 10:00 |
| 线上初赛 | 11 月 29 日 10:00–18:00 |
| 晋级名单公布 | 12 月 1 日 |
| 线下决赛及 After Party | 12 月 13 日 |

- 面向本科、硕士和博士在校生。每队 1–3 人，每人限加入一队。每位成员都要单独填表，队名、队长姓名及队伍人数须一致，含大小写。报名审核预计两工作日内邮件通知，FAQ 以加入官方群作为报名成功的标志。
- 报名截止前变更成员，联系坤坤小助手（微信 `Ubihr2012`）。历史模拟题访问问题可提供队名与 ID 请小助手处理。不便上传简历可使用报名入口的“创建微简历”。
- 允许用 AI 讨论方案、生成代码、调试和优化。参赛者负责正确性、许可和合规。无需提交 AI 聊天记录或公开源码，晋级队伍须配合审核计分代码及第三方来源。
- 冠、亚、季军团队奖金分别为 5 万、3 万和 1 万元，另有证书和个人奖品。入围决赛团队有赛事礼包。

## 提交与反馈（FAQ 7–17、21–25、27、33–41、52、64、72）

- **Run** 检查样例，**Submit** 跑完整测试与性能评测。正式初赛沿用模拟赛的网页界面，并更新实时榜单。当前提交入口是网页，没有公开后台提交接口。FAQ 说明进入评测序列的 Submit 会扣次数，同时明确 Run 和 Submit 共用并发名额。
- 出现 `EVALUATION_IN_PROGRESS` 时，账号已有任务在运行或排队。刷新或关闭页面无法立即释放名额，平台暂不支持手动中止。异常卡住时，向官方提交题目、提交编号、发生时间及报错。
- 18:00 前须由服务器成功接收并记录 Submit，满足这一条件的提交可在截止后评完并计分。开赛前和 18:00 起服务器收到的新提交均不计分。
- `ACCEPTED` 表示在线评测通过。源码还会复核实现范围、融合方式和是否遵守评测规则。
- 经确认的平台故障可重评原提交，保留原始代码和接收时间。初步成绩公布后有 24 小时申诉期。技术问题和申诉可联系 [hackathon@ubiquant.com](mailto:hackathon@ubiquant.com) 或官方答疑群。

## 评测环境与允许的实现（FAQ 8、12–14、18、20、29、32、45–48、62–63、65、67–71、74）

| 项目 | 官方披露 |
| --- | --- |
| GPU | Hopper H20，96 GB HBM3，初赛独占单卡 |
| 工具链 | CUDA 13.0、CUDA C++、Triton 3.4.0、CuTe DSL 4.3.5 |
| 驱动、PyTorch 和频率 | FAQ 未给出具体驱动或 PyTorch 版本。频率答复指向 H20 96 GB 官方规格，未给出评测目标频率数值 |
| 题面 | 提供参考语义、性能用例的输入规模、精度与边界要求。评测会额外覆盖正确性用例 |
| Shape 特化 | 允许按实际 shape 选择 kernel、分块或调度。每条路径须基于当次输入完成计算 |

CUDA C++ 正式评测编译命令（FAQ 67）：

```bash
nvcc -std=c++20 -O2 -Xcompiler -fPIC -arch=compute_90a -code=sm_90a -shared -o evaluation.so solution.cu -lcublas
```

命令中未列出 `--use_fast_math`。链接了 `-lcublas`，FAQ 仍说明原则上不支持直接用现成 cuBLAS 实现赛题。CUDA 设备端 `asm volatile`、Triton `tl.inline_asm_elementwise` 和 CuTe DSL 内联 PTX 可以使用，前提是 H20 工具链支持相应指令且符合题面规则。

| 类别 | 允许的头文件或模块（FAQ 74） |
| --- | --- |
| CUDA 与 cuBLAS 头文件 | `cuda.h`, `cuda_runtime.h`, `cuda_runtime_api.h`, `cuda_fp16.h`, `cuda_bf16.h`, `cuda_fp8.h`, `cuda_pipeline.h`, `cooperative_groups.h`, `cublas_v2.h`, `device_launch_parameters.h`, `mma.h`, `vector_types.h`, `vector_functions.h` |
| C 标准库 | `stdint.h`, `stddef.h`, `stdlib.h`, `stdio.h`, `string.h`, `math.h`, `limits.h`, `float.h`, `assert.h`, `inttypes.h`, `stdbool.h` |
| C++ 标准库 | `algorithm`, `array`, `bit`, `cassert`, `cfloat`, `cinttypes`, `climits`, `cmath`, `cstddef`, `cstdint`, `cstdio`, `cstdlib`, `cstring`, `functional`, `initializer_list`, `limits`, `numeric`, `tuple`, `type_traits`, `utility`, `vector` |
| Triton Python 导入 | `triton`, `numpy`, `math`, `typing`, `functools`, `itertools`, `collections`, `operator`, `dataclasses`, `enum` |
| CuTe DSL Python 导入 | 上述模块加 `cutlass`（含 `cutlass.cute`） |

`math_constants.h` 和 `cublasLt.h` 不在名单内。需要无穷大可用 `<math.h>` 的 `INFINITY`。全局禁用项依然适用，包括 Triton 的 `tl.sort`、`tl.topk`，CUDA C++ 的 Thrust、`std::sort`、`std::stable_sort`、`qsort` 等。Python 提交不得调用 PyTorch 算子代做计算，Triton 提交也不得用 CuPy 代算。

## 计时、L2 与跨调用状态（FAQ 19、28、30、40–44、61、66、75–76、78）

1. **计时定义。** FAQ 42 明确采用一次 `solution` 调用的 device 侧 CUDA Event 时间跨度。每个正式性能用例预热后串行采样 100 次，取中位数。调用发起的 GPU 工作均计入，包括 kernel、索引与元数据处理、临时缓冲区初始化和输出写回。调用中的同步若让 GPU 在 Event 区间内等待，也会计入。FAQ 19 的早期简答写的是 “end2end”，具体操作边界按 FAQ 42。
2. **每轮准备。** 刷新输入 → 预填输出 → 清理 L2 → 计时。排队、编译、预热、评测器的输入刷新、输出预分配、L2 清理和正确性验证在计时区间外。各组与各性能用例分别测量。FAQ 不推荐初赛使用自定义 CUDA stream。
3. **允许复用的状态。** 可以复用 workspace 存储和与输入数据无关的信息。由设备输入内容派生、属于计时范围的中间结果或调度信息须在每次调用中生成。输入会随机刷新，输出和输入相关的计算结果不能跨样本复用。
4. **持久化 L2。** FAQ 75 和 78 允许 L2 cache hint、持久化 L2 预留和访问策略窗口用于数据驻留，每次仍须对当次输入完成计算。FAQ 78 说明评测器目前不会清掉持久化 L2。
5. **脏行写回。** FAQ 78 确认使用写入式 L2 清理，留下脏行，并称暂不改清理方式。FAQ 76 对所观察到的 L2 状态称并非有意如此设计，FAQ 78 则称写入式清理为有意设计。两条对设计意图的表述有出入。FAQ 76 对常规 cache hint 的答复是允许。

## 计分与晋级（FAQ 21、23–24、73、77；赛制 3.4–3.6）

单题有 `n` 个性能用例，基础分为 `S`。对每个用例，用标程耗时 `B_j` 除以提交耗时 `R_j`，把比值封顶为 1.5，再按 `S/n` 加权。用例分数相加后，单题得分四舍五入到 4 位小数。

```text
Score = round((S / n) × Σ min(1.5, B_j / R_j), 4)
```

- FAQ 77 明确网站此前用总耗时计算加速比的公式已过时，采用《赛制介绍》的逐用例公式。提交后平台会显示每个用例的得分。标程配置在开赛时公布并冻结。FAQ 77 未单独确认是否直接展示每例标程耗时。
- 每题取最高**有效**提交得分，五题再相加。三题基础分 1000、两题基础分 1500，共 6000 分，最高 9000 分。无有效成绩的题目记 0 分。
- 总分前 16 支队伍晋级，总分相同按首次达到该分的有效提交的服务器接收时间排序。成绩经代码复核和申诉处理后确定。

## 决赛与诚信（FAQ 25–26、36、49–51、65；诚信守则）

- 目前的决赛说明是在线下、单机多卡，为固定版本 IQuest-Q1 构建完整推理引擎，在 1,200 秒内尽可能多地正确解答 MATH-500。允许 AI 辅助，细则在初赛后公布。
- “贪心一致”目前指解码每一步选择该模型预测概率最大的 token，FAQ 未要求输出与 BF16 基线逐 token 相同。最终会人工审核代码与成绩。
- 队伍应独立参赛。不得共享参赛凭据、策略代码，或擅自转载赛事资料。主办方在初赛、决赛后复核，预存答案或绕过评测不属于有效优化。

