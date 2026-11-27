# IQuest Kernel Wiki

面向 IQuest Kernel Competition 的 Codex Skill，目标为 NVIDIA H20 上的 CUDA C++、Triton 和 CuTe DSL 算子优化。

在本仓库启动 Codex，使用 `$iquest-kernel`，附上题面、当前实现或要查的算子名称。入口见 [SKILL.md](.agents/skills/iquest-kernel/SKILL.md)。

```text
$iquest-kernel 在 H20 上优化这道题。根据题目 shape、dtype 和评测口径，找对应的优化策略和上游实现。
```

正式备赛从 [赛制与 FAQ](.agents/skills/iquest-kernel/references/competition.md) 开始，查看提交额度、计时和缓存规则、编译环境与依赖白名单。入口按五道预告题路由，各页给出按 shape 选择的优化起点、验证项和上游实现。硬件规格见 [H20 规格](.agents/skills/iquest-kernel/references/h20.md)。公开实现的选取参考 [KernelWiki 的仓库索引](https://github.com/mit-han-lab/KernelWiki/blob/master/queries/by-repo.md)。

五道题的参考页均链接到优化案例。每条案例注明 PR、源码、论文或技术博客，给出可在 H20 上尝试的改动和对应的验证条件。
