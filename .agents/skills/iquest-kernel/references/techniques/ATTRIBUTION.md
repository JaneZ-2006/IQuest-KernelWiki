<!-- kind: reference; trust: upstream; scope: 技巧页的来源、许可证与修改说明（ForgeKernel, Apache-2.0） -->
# 技巧页的来源与许可证

`cuda-cpp/` 和 `cute-dsl/` 下的技巧页（`mbarrier_helpers.md` 等本仓库新写的页除外，见下）是根据
[ForgeKernel](https://github.com/OpenBMB/ForgeKernel)（Copyright 2026 The ForgeKernel Authors）知识库 `hw_kb/` 的条目改写的：
`cuda-cpp/` 来自 `hw_kb/cuda/sm100`，`cute-dsl/` 来自 `hw_kb/cutedsl/sm90`，取自上游 commit `cf3848d`。

ForgeKernel 以 Apache License 2.0 授权。按其第 4 条：
- 许可证全文：[LICENSE-ForgeKernel](LICENSE-ForgeKernel)
- 上游的 NOTICE 文件：[NOTICE-ForgeKernel](NOTICE-ForgeKernel)
- **修改说明**：每一页都经过改写，不是原文。改动包括：译成中文并压缩成「症状 / 做法 / 判据 / 上游数字 / 陷阱 / 来源」的固定格式；
  删去依赖 Blackwell 特性（tcgen05、TMEM、CTA pair、256 位访存、packed f32x2）的内容；改写成 SM90（H20）适用的写法；
  加上本仓库的分类元数据（首行注释）、证据分级，以及标为「评测平台实测」的 H20 结论。上游的数字（H100 / B200 上测得）保留原意。
  每页末尾的「来源」一节给出对应的上游条目。

本仓库新写、不来自 ForgeKernel 的页：`cuda-cpp/mbarrier_helpers.md`、`cuda-cpp/load_cache_hint_dirty_l2.md`、`cuda-cpp/fill_gpu_one_shot_chunks.md`。
