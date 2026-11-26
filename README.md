# IQuest Kernel Wiki

面向 IQuest Kernel Competition 的 Codex Skill，目标为 NVIDIA H20 上的 CUDA C++、Triton 和 CuTe DSL 算子优化。

在本仓库启动 Codex，使用 `$iquest-kernel`，附上题面、当前实现或要查的算子名称。入口见 [SKILL.md](.agents/skills/iquest-kernel/SKILL.md)。

```text
$iquest-kernel 在 H20 上优化这道题。根据题目 shape、dtype 和评测口径，找对应的优化策略和上游实现。
```

入口按五道正式题路由，各页给出 shape 对应的优化起点、常见验证项，以及 CUDA C++、Triton 和 CuTe DSL 的上游实现。另附 [H20 规格](.agents/skills/iquest-kernel/references/h20.md)、[H20 评测机实测](.agents/skills/iquest-kernel/references/h20-probe.md)、[赛制与 FAQ 摘要](.agents/skills/iquest-kernel/references/competition.md) 和摘自 ForgeKernel 知识库的 [SM90 机制速查](.agents/skills/iquest-kernel/references/sm90-mechanisms.md)。公开实现的选取参考 [KernelWiki 的仓库索引](https://github.com/mit-han-lab/KernelWiki/blob/master/queries/by-repo.md)。

`references/general/` 另有正式题以外的通用知识：公开题库的速查表（84 题的接口、容差、尺寸），逐元素、归约、卷积与池化、稠密矩阵乘四类算子的做法，以及小用例固定开销和无硬件计数器时的测量方法，其中标明「评测机实测」的数字来自模拟赛。

`references/techniques/` 是 ForgeKernel 知识库（Apache-2.0）逐条压缩成的技巧页：`cuda-cpp/` 来自它的 CUDA 模式条目，`cute-dsl/` 来自 CuTe DSL 的 SM90 条目，依赖 Blackwell 特性的条目没有移植。[索引](.agents/skills/iquest-kernel/references/techniques/index.md) 按算子类别列出每页的症状、SM90 适用性和上游证据强度。

五道题的参考页均链接到优化案例。每条案例注明 PR、源码、论文或技术博客，给出可在 H20 上尝试的改动和对应的验证条件。
