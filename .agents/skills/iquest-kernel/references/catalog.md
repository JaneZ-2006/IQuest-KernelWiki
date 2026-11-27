# 知识目录（按可信度和用途）

由各页首行的元数据生成（`agent/knowledge.py catalog`），不要手改。检索时先看可信度：下面的顺序就是冲突时谁说了算。

## 规则（必须遵守）

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [competition](competition.md) | constraint | 赛制与 FAQ 1–78 要点（计分、计时与 L2、白名单、提交额度、shape 特化）+ 队内实测补充；原文见 rules/ |

## 评测机 H20 实测

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [h20-probe](h20-probe.md) | measurement | 评测机上实测的带宽上限、固定开销、同步与逐元素函数代价 |
| [general/fixed-overhead](general/fixed-overhead.md) | method | 小用例的固定开销清单与测量方法 |
| [tricks](tricks.md) | method | 评测机 H20 上实测过的优化技巧清单（访存 M1–M7、固定开销与收尾 O1–O5、计算 C1–C6），每条带平台实测数字和代码位置 |

## 实测与估算混合（页内逐条标注）

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [general/elementwise](general/elementwise.md) | operator-guide | 逐元素算子 |
| [general/gemm](general/gemm.md) | operator-guide | 稠密矩阵乘类算子 |
| [general/reduction](general/reduction.md) | operator-guide | 归约、归一化、前缀类算子 |
| [general/stencil-conv-pool](general/stencil-conv-pool.md) | operator-guide | 模板、卷积、池化类算子 |

## 从公开资料机械提取

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [general/problem-bank](general/problem-bank.md) | catalog | 公开题库的接口、容差、用例尺寸 |

## 规格与由规格推出的估算

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [h20](h20.md) | hardware | H20 规格表、SM90 资源上限、按规格估算的方法 |

## 上游在 H100 / B200 上实测（H20 未验证）

| 页面 | 用途 | 内容 |
| --- | --- | --- |
| [cases/batch-invariant-gqa](cases/batch-invariant-gqa.md) | case-study | 正式题 batch-invariant-gqa 的上游实现与 PR 案例 |
| [cases/fp8-moe](cases/fp8-moe.md) | case-study | 正式题 fp8-moe 的上游实现与 PR 案例 |
| [cases/isa-indexer](cases/isa-indexer.md) | case-study | 正式题 isa-indexer 的上游实现与 PR 案例 |
| [cases/sink-attention](cases/sink-attention.md) | case-study | 正式题 sink-attention 的上游实现与 PR 案例 |
| [cases/swiglu-backward](cases/swiglu-backward.md) | case-study | 正式题 swiglu-backward 的上游实现与 PR 案例 |
| [sm90-mechanisms](sm90-mechanisms.md) | mechanism | 指令级做法速查（上游在 H100 / B200 上的读数） |
| [batch-invariant-gqa](batch-invariant-gqa.md) | operator-guide | 正式题 batch-invariant-gqa 的优化起点 |
| [fp8-moe](fp8-moe.md) | operator-guide | 正式题 fp8-moe 的优化起点 |
| [isa-indexer](isa-indexer.md) | operator-guide | 正式题 isa-indexer 的优化起点 |
| [sink-attention](sink-attention.md) | operator-guide | 正式题 sink-attention 的优化起点 |
| [swiglu-backward](swiglu-backward.md) | operator-guide | 正式题 swiglu-backward 的优化起点 |

## 技巧页（上游证据，H20 未验证，除非「H20」一列另有说明）

共 101 页，逐页的分类见 [技巧页索引](techniques/index.md)。按瓶颈类型和角色的数量：

| 瓶颈类型 | technique | starter | diagnostic | method |
| --- | --- | --- | --- | --- |
| overhead | 4 | 0 | 0 | 1 |
| memory | 16 | 1 | 4 | 0 |
| compute | 64 | 5 | 15 | 2 |
| any | 0 | 0 | 0 | 3 |

评测机探针已有结论的技巧页：[cuda-cpp/fill_gpu_one_shot_chunks](techniques/cuda-cpp/fill_gpu_one_shot_chunks.md)（limited）、[cuda-cpp/ldg_issue_order_pin](techniques/cuda-cpp/ldg_issue_order_pin.md)（limited）、[cuda-cpp/load_cache_hint_dirty_l2](techniques/cuda-cpp/load_cache_hint_dirty_l2.md)（confirmed）、[cuda-cpp/pdl_griddepcontrol_launch](techniques/cuda-cpp/pdl_griddepcontrol_launch.md)（limited）。

