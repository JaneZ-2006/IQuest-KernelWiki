---
name: iquest-kernel
description: 为 IQuest Kernel Competition 查找 NVIDIA H20 上的 CUDA C++、Triton、CuTe DSL 算子优化方案和上游实现。Use for H20 operator tuning, kernel profiling, or porting a GPU optimization to SM90.
---

# IQuest Kernel

用于比赛算子的优化检索。先从题面和 harness 取算子语义、shape、dtype、stride、误差阈值和计时边界。用实际耗时区分小形状的启动开销、低并行度、大形状的访存瓶颈和算力瓶颈。

## 硬件

查设备规格、occupancy、roofline 或 Hopper 指令条件时，读 [H20 规格与性能估算](references/h20.md)。

## 赛制来源

正式赛五道优化题、目标 H20 与三种 DSL 来自备赛需求。两个飞书链接的未登录请求跳转至登录页。提交接口、允许的库、工具链版本和计分规则以比赛题面和官方材料为准。

- [比赛赛制](https://l4x826wg3c.feishu.cn/wiki/M9BFwcYVgiTF34k9eiTckLAcngT?from=from_copylink)
- [比赛 FAQ](https://l4x826wg3c.feishu.cn/wiki/Jk1nwWk7Pij1vNkO8FCcYVCKnog?from=from_copylink)
