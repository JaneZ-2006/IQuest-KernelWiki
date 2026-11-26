<!-- kind: constraint; trust: rule; scope: 计分、计时口径、提交限制 -->
# 初赛规则与 FAQ 摘要

## 平台与提交

- 线上初赛有五道单算子优化题，允许 AI 辅助。环境为 H20 96 GB HBM3，平台支持 CUDA C++、Triton 和 CuTe DSL，FAQ 确认后者用 CUTLASS 4.3.5 镜像。以编辑器生成的接口和正式题面为准。 [赛制 §2–3](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink) · [FAQ 28、32](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink)
- Run 检查样例。Submit 跑完整正确性与性能测试，队长账号只有一个共享评测名额。FAQ 说明平台通过网页提交。 [赛制 §3.1–3.2](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink) · [FAQ 35](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink)
- 排序和 Top-k 需自行实现。规则列出的禁用项包括 `tl.sort`、`tl.topk`、`torch.sort`、`torch.topk`、Thrust、`std::sort`、`std::stable_sort`、`qsort`。Python 提交不得用 PyTorch 算子代算，Triton 也不得用 CuPy 代算。源码复用适用原许可与正式题目的依赖、接口及融合约束。 [赛制 §2–3.3](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink)

## 计时和得分

- FAQ 的 Total GPU time 口径为预热后按形状串行测 100 次，取各形状中位数后求和。计入清零与 kernel 之间的间隙，分配的计时影响取决于同步。计分使用逐用例运行时间。每次测量会随机化输入，自定义 CUDA stream 属于 FAQ 不推荐用法。 [FAQ 28、30](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink) · [赛制 §3.4–3.5](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink)
- 每道题对各用例的 `min(T_ref / T_sol, 1.5)` 取平均，再乘该题基础分，保留四位小数。优化时关注尚未达到 1.5 倍上限的用例。只有通过完整正确性检查的提交计分，各题取最高有效成绩。 [赛制 §3.4–3.6](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink)

| 题名 | 基础分 | 单题上限 |
| --- | ---: | ---: |
| SwiGLU backward | 1000 | 1500 |
| Sink attention | 1000 | 1500 |
| Batch-invariant GQA | 1000 | 1500 |
| ISA indexer | 1500 | 2250 |
| FP8 MoE | 1500 | 2250 |

题名与分组来自赛制 §3.1。输入输出、测试形状、数学变体和开赛时冻结的基线见平台正式题面。 [赛制 §3.1、§3.4](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink)
