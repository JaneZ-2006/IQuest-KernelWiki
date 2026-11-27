<!-- kind: constraint; trust: rule; scope: 赛制与 FAQ 1–78 要点（计分、计时与 L2、白名单、提交额度、shape 特化）+ 队内实测补充；原文见官方飞书链接 -->
# IQuest Kernel Competition 赛制与 FAQ

2026-11-27（北京时间）核对官方赛制与更新后的 FAQ（第 1–78 条）。正式题面及赛前新公告决定实际接口、语义、容差和版本。提交额度见 FAQ 第 72 条，计时和 L2 行为见第 42、66、75–76、78 条，计分见赛制 §3.5 和 FAQ 第 77 条。遇到官方材料冲突，通过官方答疑核对。 [赛制 §3–4][rules] · [FAQ 42、64、66、72、75–78][faq]

## 快速查阅

- [队内提交决策](#队内提交决策)
- [按 shape 分支特化](#按-shape-分支特化)
- [提交、赛程与复核](#提交赛程与复核)
- [评测镜像与代码约束](#评测镜像与代码约束)
- [性能评测与输入复用](#性能评测与输入复用)
- [L2 清理与允许的缓存策略](#l2-清理与允许的缓存策略)
- [正确性](#正确性)
- [计分与晋级](#计分与晋级)
- [报名、模拟赛与决赛](#报名模拟赛与决赛)
- [平台故障、申诉与答疑](#平台故障申诉与答疑)

## 队内提交决策

- 正式 Submit 额度有限。先在比赛时团队可用的 H20 上验证候选版本的正确性，并与该题当前最佳已验证版本对测。首次提交时，使用可在同一环境运行的正确基线。
- 用相同测试 shape、输入条件和计时口径比较完整 `solution`，按逐用例中位数判断整体性能，并留意会影响得分的单项退化。只有正确性通过且 H20 实测确认候选版本更快，才消耗正式 Submit 次数。结果持平、变慢或波动到无法确认收益时，继续本地验证和优化。

## 提交、赛程与复核

- 线上初赛为 **2026-11-29 10:00 至 18:00，UTC+8**。正式计分要求服务器在 `[10:00, 18:00)` 接收并记录 Submit。已记录的任务可以在截止后完成评测。初赛沿用模拟赛的网页界面和实时榜单。评测通过网页提交，FAQ 暂未开放后台提交。 [赛制 §1、§3.2][rules] · [FAQ 23、34–35、52–53][faq] · [比赛平台][platform]
- 全队用队长现有的 GitHub 账号进行 Run、Submit 和计分。队内可以协作开发。Run 检查样例，Submit 跑完整正确性和性能评测。Run 通过后，尺寸、dtype、边界输入、精度和额外语义仍可能导致 Submit 失败。 [赛制 §3.1–3.2][rules] · [FAQ 7、9][faq]
- Run 和 Submit 共享 **一个并发名额**，等待 GPU 也占用。遇到 `EVALUATION_IN_PROGRESS`，等待当前任务结束。刷新、开新标签页或关闭页面不会立即释放名额。FAQ 暂未提供中途终止功能。平台资源统一排队，长时间卡住时可凭时间和提交号联系答疑。 [赛制 §3.2][rules] · [FAQ 10–11、27、39][faq]
- **五题合计 100 次 Submit**。该额度自 11 月 23 日开始执行，第 72 条确认上限。进入评测队列即计次，编译失败、运行失败等无分提交也计次。FAQ 对 Run 是否扣减该总额度未单独说明。提交源码上限为 **524,288 个 JavaScript 字符串单元**，纯 ASCII 约为 512 KiB。 [赛制 §3.2][rules] · [FAQ 10、37–38、64、72][faq]
- GitHub 登录故障先核对浏览器沿用的账号是否为队长账号。反馈时提供失败时间、错误类型和操作步骤。密码、Cookie、Token 或含 `code`、`state` 的完整 OAuth 回调链接属于敏感信息。 [赛制 §4][rules] · [FAQ 16][faq]
- 允许用 AI 辅助读题、设计、生成代码、调试和优化。队伍对提交的正确性、语义、依赖、资源使用和第三方许可负责。晋级队伍须配合复核计分代码及第三方来源。AI 聊天记录和源码公开均为非必需。 [赛制 §2][rules] · [FAQ 5、25][faq]
- `ACCEPTED` 表示线上评测完成。实现范围、融合条件及诚信要求仍适用，平台在评测环节做静态检查，初赛和决赛后安排人工复核。禁止预存或获取答案后直接返回、规避评测程序、篡改评测或用外部服务代算。各队须独立参赛，账号凭据和策略代码禁止共享。赛事题目、数据、演示代码及规则材料只供本期赛事使用，传播或转载须获授权。 [赛制 §2、§3.3–3.4][rules] · [FAQ 15、33、49–51 及诚信守则][faq]

## 评测镜像与代码约束

| 项目 | 初赛已公布配置 |
| --- | --- |
| GPU | 评测期间独占单张 NVIDIA H20，Hopper，96 GB HBM3 |
| CUDA C++ | CUDA 13.0，C++20，`sm_90a` |
| Triton | 3.4.0 |
| CuTe DSL / CUTLASS | 4.3.5 |
| 测量资源 | 平台提供逐用例耗时，算力用于正式评测。Profile 接口和调试 GPU 均不开放。选手自行分析性能，可租赁同型号 GPU，成绩以平台为准 |

FAQ 说明评测机为 Hopper，未指定参赛推理框架。早期答疑提到模拟阶段尚未锁频，后续将用多轮测试和锁频等手段控制波动。编译参数以 FAQ 公布的命令为准。FAQ 对核心与显存频率只指向 H20 96 GB 规格，也未公布完整镜像清单、PyTorch 和驱动版本。编译命令未启用 `--use_fast_math`。 [FAQ 8、18、20、28–29、31–32、40–41、45–48、62、65、67–68][faq]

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
- 遇到 `Invalid code` 或 `Forbidden usage detected`，按报错中的操作名、行号和原因检查调用。若怀疑静态检查误匹配注释或字符串，可删去无关示例文本定位。仍无法定位时，向答疑渠道提供题目、语言、最小复现和错误截图。 [赛制 §3.3][rules] · [FAQ 14][faq]

## 性能评测与输入复用

| 项目 | 正式口径 |
| --- | --- |
| 采样 | 每个性能用例独立测量。预热后串行采集 **100 个样本**，按用例取中位数 |
| 每次样本的准备 | 刷新输入 → 预填输出 → **写入式清理 L2** → 开始 CUDA Event 计时 |
| CUDA Event 区间内 | 单次 `solution` 调用的设备侧时间跨度，覆盖调用发起的全部 GPU 工作，包括 kernel、索引与元数据处理、workspace 初始化及读写、输出写回和 Event 区间内因同步造成的等待 |
| CUDA Event 区间外 | 排队、编译、预热、评测器输入刷新、输出预分配和预填、清 L2、正确性校验 |
| 可跨调用复用 | workspace 的存储，与设备输入内容无关的信息，以及符合下节条件的输入或输出 L2 驻留 |
| 每次都要生成 | 依赖当次设备输入的结果、中间数据或调度信息，包括字段碰巧相同时的情形。历史输入统计量也属于输入派生信息 |

FAQ 第 19 条的端到端表述由第 42 条的 CUDA Event 口径细化。第 28 条说明页面的 Total GPU time 是各用例中位数之和，清零与 kernel 间的空隙计入，分配的计时影响取决于同步。计分使用逐用例时间。不同测试组与 case 独立测量。FAQ 不推荐自定义 CUDA stream。 [赛制 §3.4–3.5][rules] · [FAQ 19、28、30、41–44、61、63、66][faq]

### L2 清理与允许的缓存策略

- 每次采样前执行写入式 L2 清理，当前会保留持久化 L2。清理本身发生在计时区间外。如果后续算子访存触发残留脏行写回，写回开销可能出现在 Event 区间内。第 76 条称提问者观察到的 L2 状态并非有意设计。第 78 条确认写入式清理这一做法是有意设计，暂不改变。这两条对设计意图的表述应各按其问答范围理解。 [FAQ 42、66、76、78][faq]
- 允许用缓存提示改变数据驻留和淘汰，包括 `createpolicy ... evict_last`、`ld/st.global.L2::cache_hint`、`__ldcs`、`evict_first` 和访问策略窗口。允许设置 `cudaLimitPersistingL2CacheSize`，也允许在 shape 或指针变化时调用 `cudaCtxResetPersistingL2Cache()`。第 78 条确认可在首次调用时设持久化预留或输入的访问策略窗口。使用这些策略时，每次仍完整读取当次输入、重新计算并写出结果。 [FAQ 30、42、61、75–76、78][faq]
- 做 H20 对测时，记录写入式清理和持久化配置。比较缓存策略的收益时，用与评测一致的起始条件比较基线和候选版本。 [FAQ 66、76、78][faq]

## 正确性

- 平台统一发布题面、评测包和环境说明，正式开赛前的赛制表只预告题名与分值。题面会给出参考语义、输出类型、误差口径及严格条件。评测先把高精度参考转换为要求的输出类型，再根据数值范围、舍入及量化误差设定容限。每题使用统一标准，严格条件单独检查。正式题面随开赛公布具体容差。 [赛制 §3.1、§3.4][rules] · [FAQ 17、56–57、62、69–70][faq]

### 按 shape 分支特化

- **同一份提交可以按实际输入 shape 选择不同 kernel。** 可在 `solution` 入口用 `if/else` 或 `switch` 分派，也可只切换 tile 大小、调度或其他实现参数。每条分支都要从当次输入计算，满足正式题面的数学语义、容差和其他约束。 [FAQ 71][faq]
- 公开的 `Test Case Sizes` 是性能用例尺寸。输入数据现场随机生成，评测还覆盖额外正确性用例。若只给部分尺寸写特化，入口应覆盖正式题面允许的其余尺寸。 [FAQ 42、61、63、71][faq]

## 计分与晋级

每题得分为 `round_4(base_points * mean(min(T_ref[i] / T_sol[i], 1.5)))`。每个用例单独封顶，达到上限后继续缩短耗时不再增加该用例得分。若基础分为 1500，三个用例的加速比分别为 1、2/3、2/3，则得 1166.6667 分。未提交或没有有效提交的题目计零分。 [赛制 §3.4–3.5][rules] · [FAQ 73、77][faq]

- 按 FAQ 第 77 条，官网旧版的总耗时公式已过时。正式计分对每个用例先取加速比并封顶，再汇总。提交后会展示逐用例得分。该答复未确认是否公布逐用例标程耗时。 [赛制 §3.5][rules] · [FAQ 77][faq]
- 主办方测试并确定各题标程与逐用例基准时间。赛前基准属于暂定配置，开赛时冻结最终版本、用例及计时口径。标程和提交使用相同评测环境、用例与计时方法。FAQ 对满分线的额外设置、标程实现细节和赛后题解的公开安排未给出具体承诺。 [赛制 §3.4–3.5][rules] · [FAQ 58–60、73][faq]
- 各题取复核后仍有效的最高得分，四舍五入到四位小数后再相加。总分前 16 队晋级，排名依据正式总分，网站 Rating 与单题榜单独展示。总分相同时按首次达到该分的服务器接收时间排序，之后提交同分不会改写首次达到时间。 [赛制 §3.5–3.6][rules] · [FAQ 21、24、73][faq]

| 赛制预告题目 | 基础分 | 上限 |
| --- | ---: | ---: |
| SwiGLU backward | 1000 | 1500 |
| Sink attention | 1000 | 1500 |
| Batch-invariant GQA | 1000 | 1500 |
| ISA indexer | 1500 | 2250 |
| FP8 MoE | 1500 | 2250 |
| 合计 | 6000 | 9000 |

## 报名、模拟赛与决赛

- 仅面向本科、硕士、博士在校生。每队 1–3 人，每人限一队，参赛免费。每位队员单独报名，填写一致的队名、队长名、人数及大小写。报名截止与成员锁定为 11 月 27 日 18:00，截止前的成员变动联系赛事助手更新。 [赛制 §1][rules] · [FAQ 1–3、6][faq]
- 从「九坤投资招聘」公众号公布的入口报名。可上传简历或使用「创建微简历」填写信息，资料用于审核并进入赛事相关人才库。官方预计在两个工作日内通知审核结果，通过后由赛事助手邀请加入专属微信群。按 FAQ，入群即报名成功，群内备注用「队名-姓名」。 [赛制 §1][rules] · [FAQ 2–4][faq]
- 模拟体验安排为 11 月 16–27 日。FAQ 的单场模拟时段为当天 10:00 到次日 10:00，结束后榜单锁定并停止新提交和评测。晚报名想看历史模拟题，可把队名和 ID 提供给赛事助手。正式初赛为 8 小时。 [赛制赛历][rules] · [FAQ 52–55][faq]
- 晋级名单预计 12 月 1 日公布，线下决赛和赛后活动预计 12 月 13 日举行。决赛为单机多卡。FAQ 预告在 1,200 秒内为固定版本 IQuest-Q1 构建完整推理引擎并尽量正确解答 MATH-500。贪心要求指每步选模型最高概率 token，FAQ 未要求与 BF16 逐 token 一致。线下决赛可用 AI，细则在初赛后公布。 [赛制赛历][rules] · [FAQ 26、36、65][faq]
- FAQ 所列前三名队伍现金奖为 50,000、30,000、10,000 元并附证书，选手礼品分别为 XREAL One Pro、DJI Osmo Action 5 Pro、Sony WH-1000XM6。奖品支持等价定制，入围决赛队伍另有赛事礼包。 [FAQ 活动奖励][faq]

## 平台故障、申诉与答疑

- 遇到规则冲突、平台故障或技术问题，联系 `hackathon@ubiquant.com` 或官方答疑群，附题目、提交号、时间、错误信息和复现步骤。经主办方确认的平台故障可以重评，沿用原代码和原接收时间。 [赛制 §3.4、§4][rules] · [FAQ 22][faq]
- 成绩申诉窗口为初步结果公布后 24 小时。邮件附队伍、题目、提交号、异议及证据。正式晋级名单在复核和申诉处理完成后公布。 [赛制 §4][rules] · [FAQ 21–22][faq]

[rules]: https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink
[faq]: https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink
[platform]: https://competition.iquestlab.com/

## 队内实测补充（模拟赛平台上观察到的，FAQ 没写的）

规则原文只看官方链接：[赛制][rules]、[FAQ][faq]（诚信守则第 2 条：规则文档未经授权不得传播或转载，本仓库不收录全文）。下面几条是在模拟赛平台上实测的，和 FAQ 冲突时以 FAQ 为准、以平台最新行为复核。

- **`<vector>` 在 FAQ 74 的白名单里，但模拟赛中带 `<vector>` 的提交被拒过**，重新确认前不要用。`<chrono>`、`<unistd.h>`、`<ctime>` 也被拒过。
- **CuTe DSL 提交不能用 `getattr` / `hasattr`**（报 `Python introspection is not supported`），只能 import `cutlass` 系列；设备端 `cute.printf` 的输出不回显。
- **正确性检查时输出用 `zeros_like` 分配（初始为 0），只有计时阶段才预填 1.0**（Tensara `engine/runner.py` / `utils.py`）。不要依赖预填值，例如「各 block 直接累加再减 1」。
- **计时状态**：输入、输出都是冷的，L2 里是清理留下的脏行；普通 load 每读一行要先写回一行脏数据。读提示（`L1::no_allocate`、L2 `evict_first`）在只读为主的题上收益明显（triplet-margin 78.3 → 71.5 µs）。
- **持久化 L2 的实测效果和副作用**：输入能和其余工作集一起放进 60 MB 时整段常驻有效（threshold 小 / 中用例 −0.5 / −1.0 µs）；放不下时整段常驻反而变慢，部分常驻（hitRatio < 1）才有收益（threshold 4K：33 MB 21.6 → 25.9，8 MB 21.6 → 20.57）；持久化区挤占普通 L2，对靠 L2 复用工作区的计算型 kernel 有害（upper-trig-matmul n=2048 89.2 → 93.1）。持久化区上限 37.5 MB，访问窗口上限 128 MB；在计时调用内改持久化区要约 23 µs，只在形状变化时改。细节与代码位置见 [技巧清单](tricks.md) M2–M4。
- Hopper 特性在 CUDA C++ 提交里可用：`cp.async.bulk`（不需要描述符）、mbarrier、WGMMA（fp16 / e4m3 / s8）、`setmaxnreg`、PDL（`cudaLaunchKernelEx` + `griddepcontrol`）。
- **仅为模拟赛观察，不属于正式提交指引**：直接调用 `cuTensorMapEncodeTiled` 会在加载时报 `undefined symbol`，模拟赛里经手写声明的
  `dlopen("libcuda.so.1")` + `dlsym` 取到并编码成功。FAQ 74 的头文件名单没有 `<dlfcn.h>`，主办方也没有答复这种调用方式是否允许，
  官方确认前正式提交不要用；需要 TMA 时用不需要描述符的 `cp.async.bulk`，或由 CuTe DSL 生成描述符。
- 平台的逐用例时间比自租 H20 上按同一顺序测的时间低约 3 µs / 用例（launch 开销不同），大用例可直接在自租 H20 上选型，小用例只比相对快慢。
