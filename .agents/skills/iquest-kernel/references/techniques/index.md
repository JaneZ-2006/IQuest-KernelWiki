# 技巧页索引

由各页首行的元数据生成（`agent/knowledge.py index`），不要手改。每页是 ForgeKernel `hw_kb/` 一个条目的压缩版：症状、做法、判据、上游数字、陷阱。数字来自上游在 H100 / B200 上的探针，没有在 H20 上测过。`cuda-cpp/` 来自 CUDA 模式的 sm100 树（SASS 行为要在 sm_90 上复读），`cute-dsl/` 来自 CuTe DSL 的 sm90 树（认证版本 4.4.2 / 4.6.1，比赛镜像为 4.3.5）。

「上游证据」一列：gain = 该技巧本身有计时收益；mixed = 有得有失，或与其它改动捆绑；neutral = 上游实测持平或更慢，只用于诊断；static = 只有指令计数等静态读数。「SM90」一列：yes = sm_90 可用；sm_90a = 需要该目标（评测机即是）；partial / idea-only = 部分依赖 Blackwell 指令，只有思路或一部分可用。

「瓶颈类型」：该页针对的瓶颈，overhead = 小用例的固定开销，memory = 全局访存，compute = 计算 / 同步 / 寄存器。「角色」：technique = 做法，starter = 怎么把流水搭起来，diagnostic = 上游实测无收益、只用于诊断，method = 测量 / 验证方法。「前提」：解里要先有什么（张量核、异步流水、cluster）。「H20」：评测机探针对这一页说了什么（untested = 没测过；limited = 收益有上限，见该页的「H20 实测」一节；confirmed / contradicted）。字段含义和推导规则见 `agent/knowledge_classify.py`。

## launch

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/launch_identity_stamp](cuda-cpp/launch_identity_stamp.md) | 让 kernel 自己报告「跑的是哪个模板实例、以什么配置 launch 的」 | overhead | method | — | — | yes | static | untested |
| [cuda-cpp/pdl_griddepcontrol_launch](cuda-cpp/pdl_griddepcontrol_launch.md) | 同一 stream 上连续两个 kernel 用 `griddepcontrol` 交接（PDL），让后一个的 launch 间隙藏进前一个的尾部 | overhead | technique | — | multi-launch | yes | gain | limited |
| [cute-dsl/elect_one](cute-dsl/elect_one.md) | 每个 warp 恰好选一个线程去发「只能单线程发」的指令（PTX `elect.sync`） | compute, overhead | technique | — | sync-stall | yes | static | untested |
| [cute-dsl/tma_multicast_cluster](cute-dsl/tma_multicast_cluster.md) | cluster launch + TMA multicast——簇内每个 CTA 只取 1/N，由 TMA 单元广播到全簇的 smem，同一份数据的 gmem 读量降到 1/N | overhead | technique | async-pipeline, cluster, tensor-core | — | sm_90a | static | untested |

## elementwise

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/branch_free_select_mask](cuda-cpp/branch_free_select_mask.md) | 逐列有效位用 select 写，不要把位转成 float 再乘加 | compute | technique | — | slow-math | yes | mixed | untested |
| [cuda-cpp/branchfree_masked_elementwise_pass](cuda-cpp/branchfree_masked_elementwise_pass.md) | 带 mask 的逐元素段——smem 标量读移到条件外、对乘积做 select、只依赖标量的因子链写在等待之前 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment](cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment.md) | 相邻两个 f32 用一条 `cvt.rn.bf16x2.f32` 直接打成一个 32 位字 | compute | technique | — | slow-math | partial | static | untested |
| [cuda-cpp/fill_gpu_one_shot_chunks](cuda-cpp/fill_gpu_one_shot_chunks.md) | 读和逻辑上的行解耦，用一次性的小 block 铺满 GPU | memory | technique | — | load-loop | yes | mixed | limited |
| [cuda-cpp/ldg_issue_order_pin](cuda-cpp/ldg_issue_order_pin.md) | 把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环） | memory | technique | — | load-sink | yes | static | limited |
| [cuda-cpp/load_cache_hint_dirty_l2](cuda-cpp/load_cache_hint_dirty_l2.md) | 读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写 | memory | technique | — | load-loop | yes | gain | confirmed |
| [cuda-cpp/mufu_f2fp_ffma2_issue_overlap](cuda-cpp/mufu_f2fp_ffma2_issue_overlap.md) | `MUFU.EX2`、`F2FP` 打包、`FFMA2` 三类指令每条占多少发射周期、依赖延迟多长、两两混发是否互相挤占——只是账本，不是杠杆 | compute | diagnostic | — | slow-math | partial | neutral | untested |
| [cuda-cpp/reg_chain_latency_vs_issue](cuda-cpp/reg_chain_latency_vs_issue.md) | 线程内寄存器归约链，拆多累加器之前先算账——是「依赖深度 × 延迟」受限，还是「指令条数 ÷ 发射速率」受限 | any | method | — | — | idea-only | mixed | untested |
| [cuda-cpp/rmem_bf16_widen_transient](cuda-cpp/rmem_bf16_widen_transient.md) | bf16→f32 加宽要「每次使用处现加宽」，阻止编译器合并/外提加宽而常驻 f32 副本 | compute | diagnostic | — | reg-pressure, spill | yes | neutral | untested |
| [cuda-cpp/strided_loop_static_trip_guard](cuda-cpp/strided_loop_static_trip_guard.md) | 「线程不够就多绕几圈」的循环，用编译期圈数 + 运行时 guard 得到直线 SASS | compute | technique | — | branch-loop | yes | mixed | untested |
| [cuda-cpp/threshold_bitmap_predicate_select](cuda-cpp/threshold_bitmap_predicate_select.md) | 连续列区间的掩码用「两字阈值位图 + 每列位测试」，逐列的整数比较变成 `R2P` + 谓词 `FSEL` | compute | technique | — | slow-math | yes | gain | untested |
| [cute-dsl/branch_free_select_mask](cute-dsl/branch_free_select_mask.md) | 逐列有效位用谓词 + `FSEL` 做掩码，缩放折进喂 `EX2` 的 `FFMA` | compute | technique | — | branch-loop, slow-math | yes | mixed | untested |
| [cute-dsl/ew_segment_latency_schedule](cute-dsl/ew_segment_latency_schedule.md) | 逐元素段在等自己的依赖时，靠寄存器余量和「在途宽度」而不是源码顺序来填延迟 | compute | technique | — | reg-pressure, slow-math | yes | mixed | untested |
| [cute-dsl/softmax_segment_ilp](cute-dsl/softmax_segment_ilp.md) | 行最大/行求和这类逐元素段里，哪些改写真能改变 SASS 和耗时（`fmax`、宽字读标志），哪些白改 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |

## reduction

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/cluster_xchg_transport_ladder](cuda-cpp/cluster_xchg_transport_ladder.md) | cluster 内每个 CTA 交换一个 f32 的四种 DSMEM 传输写法、约束和 SASS 形态 | compute | technique | cluster | smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cp_async_bulk_s2s_cluster_exchange](cuda-cpp/cp_async_bulk_s2s_cluster_exchange.md) | 把一段 smem 用 bulk 异步拷贝整体搬进 cluster 内另一个 CTA 的 smem（对端 mbarrier 记账） | compute | technique | async-pipeline, cluster | smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/fill_gpu_one_shot_chunks](cuda-cpp/fill_gpu_one_shot_chunks.md) | 读和逻辑上的行解耦，用一次性的小 block 铺满 GPU | memory | technique | — | load-loop | yes | mixed | limited |
| [cuda-cpp/ldg_issue_order_pin](cuda-cpp/ldg_issue_order_pin.md) | 把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环） | memory | technique | — | load-sink | yes | static | limited |
| [cuda-cpp/load_cache_hint_dirty_l2](cuda-cpp/load_cache_hint_dirty_l2.md) | 读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写 | memory | technique | — | load-loop | yes | gain | confirmed |
| [cuda-cpp/merge_face_lds128_read_map](cuda-cpp/merge_face_lds128_read_map.md) | lane-major 写入（每 lane 8 B）、换线程映射后一次读 16 B 的 smem 交换面，怎么算并消掉读侧 bank 冲突 | compute | technique | — | smem-conflict | yes | mixed | untested |
| [cuda-cpp/post_wait_gather_single_trip](cuda-cpp/post_wait_gather_single_trip.md) | 依赖等待之后的 gather，把每块的 33 个相互独立的 load 作为一批发出，只付一次内存往返 | memory | technique | — | load-sink | yes | mixed | untested |
| [cuda-cpp/reg_chain_latency_vs_issue](cuda-cpp/reg_chain_latency_vs_issue.md) | 线程内寄存器归约链，拆多累加器之前先算账——是「依赖深度 × 延迟」受限，还是「指令条数 ÷ 发射速率」受限 | any | method | — | — | idea-only | mixed | untested |
| [cuda-cpp/rmem_array_runtime_index_local_frame](cuda-cpp/rmem_array_runtime_index_local_frame.md) | 线程私有数组一旦用运行时下标读写就整个落进局部栈帧，两种改法把 STACK 清零 | compute | technique | — | spill | yes | static | untested |
| [cuda-cpp/rmem_bf16_widen_transient](cuda-cpp/rmem_bf16_widen_transient.md) | bf16→f32 加宽要「每次使用处现加宽」，阻止编译器合并/外提加宽而常驻 f32 副本 | compute | diagnostic | — | reg-pressure, spill | yes | neutral | untested |
| [cuda-cpp/rmem_materialize_packed_reduce](cuda-cpp/rmem_materialize_packed_reduce.md) | 线程内对寄存器里的一行做求和/取最大时，哪些手工改写有用、哪些是空操作 | compute | technique | — | — | partial | static | untested |
| [cuda-cpp/softmax_segment_ilp](cuda-cpp/softmax_segment_ilp.md) | 具名 barrier 交接段里的三个 SASS 事实——`bar.arrive` 不是寄存器调度的栅栏、三目 max 不是 `FMNMX`、字节标志要整块读 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/strided_loop_static_trip_guard](cuda-cpp/strided_loop_static_trip_guard.md) | 「线程不够就多绕几圈」的循环，用编译期圈数 + 运行时 guard 得到直线 SASS | compute | technique | — | branch-loop | yes | mixed | untested |
| [cute-dsl/branch_free_select_mask](cute-dsl/branch_free_select_mask.md) | 逐列有效位用谓词 + `FSEL` 做掩码，缩放折进喂 `EX2` 的 `FFMA` | compute | technique | — | branch-loop, slow-math | yes | mixed | untested |
| [cute-dsl/ew_segment_latency_schedule](cute-dsl/ew_segment_latency_schedule.md) | 逐元素段在等自己的依赖时，靠寄存器余量和「在途宽度」而不是源码顺序来填延迟 | compute | technique | — | reg-pressure, slow-math | yes | mixed | untested |
| [cute-dsl/s2g_bulk_reduce](cute-dsl/s2g_bulk_reduce.md) | 用 `cp.reduce.async.bulk` 把一整块共享内存原子地**加**到全局内存（每 CTA 一条指令代替每线程 atomicAdd） | overhead | technique | — | multi-launch | yes | mixed | untested |
| [cute-dsl/softmax_segment_ilp](cute-dsl/softmax_segment_ilp.md) | 行最大/行求和这类逐元素段里，哪些改写真能改变 SASS 和耗时（`fmax`、宽字读标志），哪些白改 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |

## stencil

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/ldg_issue_order_pin](cuda-cpp/ldg_issue_order_pin.md) | 把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环） | memory | technique | — | load-sink | yes | static | limited |
| [cuda-cpp/tma_param_desc_inline_ptx](cuda-cpp/tma_param_desc_inline_ptx.md) | 内联 PTX 发 tensor-map TMA 时，`[tmap]` 直接取 `__grid_constant__` kernel 参数的地址，省掉 gmem 拷贝和 tensormap fence | compute | technique | async-pipeline | — | yes | static | untested |
| [cute-dsl/tma_im2col](cute-dsl/tma_im2col.md) | SM90 TMA 的 im2col 模式——硬件做滑窗 gather，越界位置由 TMA 单元直接填 0 | compute | technique | async-pipeline | smem-conflict, sync-stall | yes | static | untested |
| [cute-dsl/tma_ndim_oob_zerofill](cute-dsl/tma_ndim_oob_zerofill.md) | 多维 TMA `.tile` 描述符逐轴越界填零——滑窗的 halo 交给硬件，consumer 不写 mask | compute | technique | async-pipeline | smem-conflict, sync-stall | yes | static | untested |

## gather-select

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/branch_free_select_mask](cuda-cpp/branch_free_select_mask.md) | 逐列有效位用 select 写，不要把位转成 float 再乘加 | compute | technique | — | slow-math | yes | mixed | untested |
| [cuda-cpp/cp_async_bulk_1d_mbarrier_gather](cuda-cpp/cp_async_bulk_1d_mbarrier_gather.md) | 不用 tensor map 的 1D bulk 异步拷贝，按索引表逐行 gather 进 mbarrier 记账的 smem 环 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | static | untested |
| [cuda-cpp/elect_one](cuda-cpp/elect_one.md) | 用 `elect.sync` 选出唯一线程去发「每 CTA / 每 warp 只能发一次」的指令 | compute | technique | — | sync-stall | yes | static | untested |
| [cuda-cpp/ldg_prologue_mov_cctl](cuda-cpp/ldg_prologue_mov_cctl.md) | 越界行用地址钳位代替「谓词读 + 清零」，去掉读之前的一串清零指令 | memory | technique | — | load-sink | idea-only | static | untested |
| [cuda-cpp/mbarrier_ring_rolled_loop](cuda-cpp/mbarrier_ring_rolled_loop.md) | S 槽 mbarrier 环的生产者/消费者循环——保持滚动（`#pragma unroll 1` + 运行时 stage/phase）还是让编译器展开 | compute | technique | async-pipeline | branch-loop, slow-math, sync-stall | yes | mixed | untested |
| [cuda-cpp/post_wait_gather_single_trip](cuda-cpp/post_wait_gather_single_trip.md) | 依赖等待之后的 gather，把每块的 33 个相互独立的 load 作为一批发出，只付一次内存往返 | memory | technique | — | load-sink | yes | mixed | untested |
| [cuda-cpp/rmem_array_runtime_index_local_frame](cuda-cpp/rmem_array_runtime_index_local_frame.md) | 线程私有数组一旦用运行时下标读写就整个落进局部栈帧，两种改法把 STACK 清零 | compute | technique | — | spill | yes | static | untested |
| [cuda-cpp/threshold_bitmap_predicate_select](cuda-cpp/threshold_bitmap_predicate_select.md) | 连续列区间的掩码用「两字阈值位图 + 每列位测试」，逐列的整数比较变成 `R2P` + 谓词 `FSEL` | compute | technique | — | slow-math | yes | gain | untested |
| [cuda-cpp/tma_flat_restage_box_rank](cuda-cpp/tma_flat_restage_box_rank.md) | TMA 的 box 每维最多 256 个元素，更长的连续段拆成两维 `(256, run/256)`，地址函数不变、描述符多一维 | compute | technique | async-pipeline | — | yes | static | untested |
| [cute-dsl/cp_async](cute-dsl/cp_async.md) | 按运行时行号把整行从 gmem 异步搬进 smem（`cp.async` / `LDGSTS`），不经寄存器 | compute, memory | starter | — | load-sink, smem-conflict | yes | mixed | untested |
| [cute-dsl/cp_async_mbarrier_ring](cute-dsl/cp_async_mbarrier_ring.md) | `cp.async` 落地后由硬件直接 arrive 到 mbarrier，生产者不阻塞、整个环深同时在途 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | mixed | untested |
| [cute-dsl/cp_async_predicated_zfill](cute-dsl/cp_async_predicated_zfill.md) | `cp.async` 的 src-size 操作数让无效行由硬件写 0 且不读源，趟数改成运行时值 | compute, memory | technique | — | load-sink, reg-pressure, spill | yes | static | untested |
| [cute-dsl/gather_index_lane_owned](cute-dsl/gather_index_lane_owned.md) | gather 的 N 个行下标分给 N 个 lane 各持一个，取行时用 `shfl.sync.idx` 广播 | compute, memory | technique | — | load-sink, reg-pressure, spill | yes | gain | untested |
| [cute-dsl/gather_index_prefetch](cute-dsl/gather_index_prefetch.md) | 先成批读下标、再连续发起各行的取数，避免每行都等自己的下标往返 | memory | diagnostic | — | load-sink | yes | neutral | untested |
| [cute-dsl/gather_index_prefetch_predicated](cute-dsl/gather_index_prefetch_predicated.md) | 带无效行的 gather 拆成两段——下标段「钳位 select + 无条件 load + live 标志」，拷贝段「按 live 连发 cp.async / 整行 STS.128 清零」 | compute, memory | technique | — | branch-loop, load-sink, smem-conflict, spill | yes | gain | untested |
| [cute-dsl/gather_producer_lead_stack](cute-dsl/gather_producer_lead_stack.md) | gather producer 的两个杠杆叠加——lane 持下标 × 按 stage 逐个等 empty，实测超加性 | compute, memory | technique | — | load-sink, sync-stall | yes | gain | untested |
| [cute-dsl/handoff_sync_choice](cute-dsl/handoff_sync_choice.md) | producer→consumer 的流式供给用 mbarrier 逐 stage 流水，全员会合的 NamedBarrier 只留给一次性交接 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/mbarrier_wait_encoding](cute-dsl/mbarrier_wait_encoding.md) | mbarrier 等待的两种编码——挂起式等待 ↔ 非阻塞 try/test + 显式自旋 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/midchain_stage_wait](cute-dsl/midchain_stage_wait.md) | 一条 MMA 链跨两个半深度 stage 时，把第二个 stage 的等待放到链中间，让已发出的 MMA 盖住等待 | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | gain | untested |
| [cute-dsl/s2g_bulk_reduce](cute-dsl/s2g_bulk_reduce.md) | 用 `cp.reduce.async.bulk` 把一整块共享内存原子地**加**到全局内存（每 CTA 一条指令代替每线程 atomicAdd） | overhead | technique | — | multi-launch | yes | mixed | untested |

## attention

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/branch_free_select_mask](cuda-cpp/branch_free_select_mask.md) | 逐列有效位用 select 写，不要把位转成 float 再乘加 | compute | technique | — | slow-math | yes | mixed | untested |
| [cuda-cpp/branchfree_masked_elementwise_pass](cuda-cpp/branchfree_masked_elementwise_pass.md) | 带 mask 的逐元素段——smem 标量读移到条件外、对乘积做 select、只依赖标量的因子链写在等待之前 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cluster_xchg_transport_ladder](cuda-cpp/cluster_xchg_transport_ladder.md) | cluster 内每个 CTA 交换一个 f32 的四种 DSMEM 传输写法、约束和 SASS 形态 | compute | technique | cluster | smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cp_async_bulk_1d_mbarrier_gather](cuda-cpp/cp_async_bulk_1d_mbarrier_gather.md) | 不用 tensor map 的 1D bulk 异步拷贝，按索引表逐行 gather 进 mbarrier 记账的 smem 环 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | static | untested |
| [cuda-cpp/cp_async_bulk_s2s_cluster_exchange](cuda-cpp/cp_async_bulk_s2s_cluster_exchange.md) | 把一段 smem 用 bulk 异步拷贝整体搬进 cluster 内另一个 CTA 的 smem（对端 mbarrier 记账） | compute | technique | async-pipeline, cluster | smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/cta_pair_consumer_peek](cuda-cpp/cta_pair_consumer_peek.md) | `mbarrier.try_wait` 式的非阻塞 peek 只在「后面确实还有一次等待」时才发 | compute | technique | cluster | sync-stall | partial | gain | untested |
| [cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment](cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment.md) | 相邻两个 f32 用一条 `cvt.rn.bf16x2.f32` 直接打成一个 32 位字 | compute | technique | — | slow-math | partial | static | untested |
| [cuda-cpp/elect_one](cuda-cpp/elect_one.md) | 用 `elect.sync` 选出唯一线程去发「每 CTA / 每 warp 只能发一次」的指令 | compute | technique | — | sync-stall | yes | static | untested |
| [cuda-cpp/fill_gpu_one_shot_chunks](cuda-cpp/fill_gpu_one_shot_chunks.md) | 读和逻辑上的行解耦，用一次性的小 block 铺满 GPU | memory | technique | — | load-loop | yes | mixed | limited |
| [cuda-cpp/ldg_issue_order_pin](cuda-cpp/ldg_issue_order_pin.md) | 把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环） | memory | technique | — | load-sink | yes | static | limited |
| [cuda-cpp/ldg_issue_pin_structural_fence](cuda-cpp/ldg_issue_pin_structural_fence.md) | 全局读直接喂 `mma.sync` 时用结构性栅栏钉住 `LDG`；稳态批次先量提前量，别硬钉 | compute, memory | technique | — | load-sink, reg-pressure, spill | idea-only | mixed | untested |
| [cuda-cpp/ldg_prologue_mov_cctl](cuda-cpp/ldg_prologue_mov_cctl.md) | 越界行用地址钳位代替「谓词读 + 清零」，去掉读之前的一串清零指令 | memory | technique | — | load-sink | idea-only | static | untested |
| [cuda-cpp/load_cache_hint_dirty_l2](cuda-cpp/load_cache_hint_dirty_l2.md) | 读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写 | memory | technique | — | load-loop | yes | gain | confirmed |
| [cuda-cpp/mbarrier_ring_rolled_loop](cuda-cpp/mbarrier_ring_rolled_loop.md) | S 槽 mbarrier 环的生产者/消费者循环——保持滚动（`#pragma unroll 1` + 运行时 stage/phase）还是让编译器展开 | compute | technique | async-pipeline | branch-loop, slow-math, sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_ring_unrolled_const_addr](cuda-cpp/mbarrier_ring_unrolled_const_addr.md) | 把 S 槽 mbarrier 环的生产者按 S 手工展开，stage 变编译期常量，barrier/槽地址折成「基址+立即数」 | compute | diagnostic | async-pipeline | branch-loop, sync-stall | partial | neutral | untested |
| [cuda-cpp/mbarrier_try_wait_fastpath_layout](cuda-cpp/mbarrier_try_wait_fastpath_layout.md) | 识别 ptxas 给 mbarrier 等待的重试块选的三种布局，并说明不必手写「快路径」 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cuda-cpp/mbarrier_wait_encoding](cuda-cpp/mbarrier_wait_encoding.md) | mbarrier 等待的三种编码（带 hint 的 try_wait / 无 hint 的 try_wait / test_wait 自旋）怎么选 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_wait_scope](cuda-cpp/mbarrier_wait_scope.md) | 按 barrier 逐个选 mbarrier wait/arrive 的 `.sem.scope`，别让 cluster 作用域的 acquire 把 L1 冲掉 | compute | technique | async-pipeline | sync-stall | partial | mixed | untested |
| [cuda-cpp/merge_face_lds128_read_map](cuda-cpp/merge_face_lds128_read_map.md) | lane-major 写入（每 lane 8 B）、换线程映射后一次读 16 B 的 smem 交换面，怎么算并消掉读侧 bank 冲突 | compute | technique | — | smem-conflict | yes | mixed | untested |
| [cuda-cpp/mma_sync_hmma_run_register_feed](cuda-cpp/mma_sync_hmma_run_register_feed.md) | 寄存器喂数的 `mma.sync`（`HMMA.16816.F32`）串在 SASS 里为什么长那样——累加器距离、A 四元组落位与 `MOV`、展开与滚动 | compute | diagnostic | tensor-core | — | partial | neutral | untested |
| [cuda-cpp/mufu_f2fp_ffma2_issue_overlap](cuda-cpp/mufu_f2fp_ffma2_issue_overlap.md) | `MUFU.EX2`、`F2FP` 打包、`FFMA2` 三类指令每条占多少发射周期、依赖延迟多长、两两混发是否互相挤占——只是账本，不是杠杆 | compute | diagnostic | — | slow-math | partial | neutral | untested |
| [cuda-cpp/pipeline_tma_producer_try_acquire_lookahead](cuda-cpp/pipeline_tma_producer_try_acquire_lookahead.md) | TMA / bulk 生产者发完一拍后，用 `test_wait` 提前探一次下一拍要等的 empty，探到就跳过阻塞等待 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/pipeline_tma_umma_stage_count](cuda-cpp/pipeline_tma_umma_stage_count.md) | 操作数环的深度 S 该多深——加深到饱和为止，不是越深越好；以及每 CTA 的 smem 上限 | compute | technique | async-pipeline, tensor-core | sync-stall | partial | gain | untested |
| [cuda-cpp/post_wait_gather_single_trip](cuda-cpp/post_wait_gather_single_trip.md) | 依赖等待之后的 gather，把每块的 33 个相互独立的 load 作为一批发出，只付一次内存往返 | memory | technique | — | load-sink | yes | mixed | untested |
| [cuda-cpp/rmem_bf16_widen_transient](cuda-cpp/rmem_bf16_widen_transient.md) | bf16→f32 加宽要「每次使用处现加宽」，阻止编译器合并/外提加宽而常驻 f32 副本 | compute | diagnostic | — | reg-pressure, spill | yes | neutral | untested |
| [cuda-cpp/rmem_materialize_packed_reduce](cuda-cpp/rmem_materialize_packed_reduce.md) | 线程内对寄存器里的一行做求和/取最大时，哪些手工改写有用、哪些是空操作 | compute | technique | — | — | partial | static | untested |
| [cuda-cpp/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128](cuda-cpp/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md) | 16 位交换面用 `ldmatrix.x4.trans` / `stmatrix.x4` 整块读写，代替逐元素 `LDS.U16` / `STS.U16` | compute | technique | async-pipeline, tensor-core | smem-conflict | partial | static | untested |
| [cuda-cpp/smem_sw64_row_face_store_width](cuda-cpp/smem_sw64_row_face_store_width.md) | lane = 行、行距 64 B 的 `SWIZZLE_64B` 暂存面，每个 lane 每次要写满 16 B，逐字窄写是 4 路 bank 冲突 | compute | technique | tensor-core | smem-conflict | yes | mixed | untested |
| [cuda-cpp/softmax_segment_ilp](cuda-cpp/softmax_segment_ilp.md) | 具名 barrier 交接段里的三个 SASS 事实——`bar.arrive` 不是寄存器调度的栅栏、三目 max 不是 `FMNMX`、字节标志要整块读 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store](cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store.md) | 结果从寄存器 → 转 bf16 → 带 swizzle 映像的 smem 暂存面 → `fence.proxy.async` → 会合 → TMA store → bulk group 记账 | compute | technique | async-pipeline, tensor-core | smem-conflict, sync-stall | partial | mixed | untested |
| [cuda-cpp/teardown_subset_rendezvous_early_exit](cuda-cpp/teardown_subset_rendezvous_early_exit.md) | 收尾的会合只让相关的 warp 参加（具名 barrier 计数只覆盖子集），其余角色做完自己的事直接退出 | compute | technique | async-pipeline | sync-stall | idea-only | static | untested |
| [cuda-cpp/threshold_bitmap_predicate_select](cuda-cpp/threshold_bitmap_predicate_select.md) | 连续列区间的掩码用「两字阈值位图 + 每列位测试」，逐列的整数比较变成 `R2P` + 谓词 `FSEL` | compute | technique | — | slow-math | yes | gain | untested |
| [cuda-cpp/tma_3d_operand_box_2cta](cuda-cpp/tma_3d_operand_box_2cta.md) | 一个 stage 沿连续维跨 n 个 SW128 原子时，把连续维切成 `(64, n)` 的 rank-3 map，一条 `UTMALDG.3D` 搬完 | compute | diagnostic | async-pipeline, cluster, tensor-core | — | partial | neutral | untested |
| [cuda-cpp/tma_flat_restage_box_rank](cuda-cpp/tma_flat_restage_box_rank.md) | TMA 的 box 每维最多 256 个元素，更长的连续段拆成两维 `(256, run/256)`，地址函数不变、描述符多一维 | compute | technique | async-pipeline | — | yes | static | untested |
| [cuda-cpp/tma_param_desc_inline_ptx](cuda-cpp/tma_param_desc_inline_ptx.md) | 内联 PTX 发 tensor-map TMA 时，`[tmap]` 直接取 `__grid_constant__` kernel 参数的地址，省掉 gmem 拷贝和 tensormap fence | compute | technique | async-pipeline | — | yes | static | untested |
| [cuda-cpp/tma_refill_post_wait_hoist](cuda-cpp/tma_refill_post_wait_hoist.md) | TMA producer 把下一拍的地址 / 坐标 / tx 字节数在 empty wait 之前算好，并用空的 `asm volatile("" : "+r"(v))` 钉住，防止编译器把它们沉回 wait 之后 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cuda-cpp/tmem_ld_epilogue_issue_order](cuda-cpp/tmem_ld_epilogue_issue_order.md) | 分块 epilogue 里「读回 / 转换 / `st.shared` / `fence.proxy.async` / 会合 / TMA store」的硬顺序边，以及源码重排在 SASS 里到底留下什么 | compute, memory | diagnostic | tensor-core | load-sink, sync-stall | partial | neutral | untested |
| [cuda-cpp/tmem_wide_readback_stsm_mn_box](cuda-cpp/tmem_wide_readback_stsm_mn_box.md) | 累加器 → bf16 → 每 warp 私有的暂存盒时，用 `stmatrix.trans` 一条指令写 4 个 8×8 矩阵，代替逐元素 `st.shared.u16` | compute | technique | tensor-core | smem-conflict | partial | static | untested |
| [cuda-cpp/umma_issue_chain_precomputed_desc](cuda-cpp/umma_issue_chain_precomputed_desc.md) | mbarrier 环形流水的消费循环按环深 S（或 lcm(S, P)）展开，让 stage 号、barrier 地址、phase 变成编译期常量，去掉每拍的 `% S` 除法 | compute | technique | tensor-core | branch-loop, slow-math, sync-stall | idea-only | mixed | untested |
| [cuda-cpp/umma_issue_form](cuda-cpp/umma_issue_form.md) | 单线程发射角色怎么选出那一个线程——`lane == 0` 分支 vs `elect.sync`，以及它在 SASS 和发射节奏上的差别 | compute | technique | tensor-core | branch-loop, sync-stall | partial | mixed | untested |
| [cuda-cpp/umma_mainloop_wrap_segment_issue_floor](cuda-cpp/umma_mainloop_wrap_segment_issue_floor.md) | 只夹住 wait 的 `%clock64` 打点法，把消费 warp 每拍的时间拆成「等待」和「wrap 段」，判断瓶颈是喂数还是发射 | compute | method | tensor-core | sync-stall | idea-only | neutral | untested |
| [cuda-cpp/umma_smem_operand_sts128_publish](cuda-cpp/umma_smem_operand_sts128_publish.md) | 寄存器里算出来的 bf16 MMA 操作数，用手写 `st.shared.v4` 写成与 TMA `SWIZZLE_128B` 逐字节相同的 smem 面，再经 `fence.proxy.async` 发布给 MMA | compute | technique | tensor-core | — | idea-only | static | untested |
| [cuda-cpp/warp_specialization](cuda-cpp/warp_specialization.md) | 用 `setmaxnreg` 在 warpgroup 之间按角色重新分配寄存器，让重角色不 spill | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/branch_free_select_mask](cute-dsl/branch_free_select_mask.md) | 逐列有效位用谓词 + `FSEL` 做掩码，缩放折进喂 `EX2` 的 `FFMA` | compute | technique | — | branch-loop, slow-math | yes | mixed | untested |
| [cute-dsl/cfrag_elementwise_fastpath](cute-dsl/cfrag_elementwise_fastpath.md) | WGMMA 累加器上的逐元素段压到每元素 1 FFMA + 1 EX2 + 0.5 F2FP | compute, memory | diagnostic | tensor-core | load-sink, slow-math | sm_90a | neutral | untested |
| [cute-dsl/cfrag_epilogue_stmatrix](cute-dsl/cfrag_epilogue_stmatrix.md) | WGMMA fp32 累加器降成 fp16，用 `stmatrix.x4` 无冲突写进 swizzle SMEM 再 TMA store | compute | technique | tensor-core | smem-conflict, spill | sm_90a | static | untested |
| [cute-dsl/cfrag_fused_pack_liveness](cute-dsl/cfrag_fused_pack_liveness.md) | C-fragment 逐元素段的寄存器记账，以及 N 轴广播标量改成每 warp 取一次 + `shfl` 广播 | compute | diagnostic | tensor-core | reg-pressure, smem-conflict, spill | sm_90a | neutral | untested |
| [cute-dsl/cp_async](cute-dsl/cp_async.md) | 按运行时行号把整行从 gmem 异步搬进 smem（`cp.async` / `LDGSTS`），不经寄存器 | compute, memory | starter | — | load-sink, smem-conflict | yes | mixed | untested |
| [cute-dsl/cp_async_mbarrier_ring](cute-dsl/cp_async_mbarrier_ring.md) | `cp.async` 落地后由硬件直接 arrive 到 mbarrier，生产者不阻塞、整个环深同时在途 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | mixed | untested |
| [cute-dsl/cp_async_predicated_zfill](cute-dsl/cp_async_predicated_zfill.md) | `cp.async` 的 src-size 操作数让无效行由硬件写 0 且不读源，趟数改成运行时值 | compute, memory | technique | — | load-sink, reg-pressure, spill | yes | static | untested |
| [cute-dsl/ew_segment_latency_schedule](cute-dsl/ew_segment_latency_schedule.md) | 逐元素段在等自己的依赖时，靠寄存器余量和「在途宽度」而不是源码顺序来填延迟 | compute | technique | — | reg-pressure, slow-math | yes | mixed | untested |
| [cute-dsl/fixed_container_tile_loop](cute-dsl/fixed_container_tile_loop.md) | 寄存器工作集在 tile 循环外只建一次、逐 tile 覆写，使峰值等于各容器之和 | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/flat_tv_r2s_cfrag](cute-dsl/flat_tv_r2s_cfrag.md) | 用平坦 smem 布局 + 平坦 TV copy 把 WGMMA 的 C 片段以每线程一条 128-bit STS、零 bank 冲突写入共享内存 | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/gather_index_lane_owned](cute-dsl/gather_index_lane_owned.md) | gather 的 N 个行下标分给 N 个 lane 各持一个，取行时用 `shfl.sync.idx` 广播 | compute, memory | technique | — | load-sink, reg-pressure, spill | yes | gain | untested |
| [cute-dsl/gather_index_prefetch](cute-dsl/gather_index_prefetch.md) | 先成批读下标、再连续发起各行的取数，避免每行都等自己的下标往返 | memory | diagnostic | — | load-sink | yes | neutral | untested |
| [cute-dsl/gather_index_prefetch_predicated](cute-dsl/gather_index_prefetch_predicated.md) | 带无效行的 gather 拆成两段——下标段「钳位 select + 无条件 load + live 标志」，拷贝段「按 live 连发 cp.async / 整行 STS.128 清零」 | compute, memory | technique | — | branch-loop, load-sink, smem-conflict, spill | yes | gain | untested |
| [cute-dsl/gather_producer_lead_stack](cute-dsl/gather_producer_lead_stack.md) | gather producer 的两个杠杆叠加——lane 持下标 × 按 stage 逐个等 empty，实测超加性 | compute, memory | technique | — | load-sink, sync-stall | yes | gain | untested |
| [cute-dsl/handoff_sync_choice](cute-dsl/handoff_sync_choice.md) | producer→consumer 的流式供给用 mbarrier 逐 stage 流水，全员会合的 NamedBarrier 只留给一次性交接 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/ldmatrix_stmatrix](cute-dsl/ldmatrix_stmatrix.md) | 16-bit smem 面与 MMA 片段之间只用 `ldmatrix` / `stmatrix`（LDSM / STSM）搬运，不逐元素 LDS/STS | compute | technique | tensor-core | smem-conflict, spill | yes | mixed | untested |
| [cute-dsl/ldmatrix_wideK_conflict_free_face](cute-dsl/ldmatrix_wideK_conflict_free_face.md) | 宽 K 的 16-bit 操作数面用 K_SW128 swizzle（或奇数倍 16 B 行距）使 `ldmatrix` 每个相位无 bank 冲突 | compute | technique | tensor-core | smem-conflict | yes | mixed | untested |
| [cute-dsl/mbarrier_wait_encoding](cute-dsl/mbarrier_wait_encoding.md) | mbarrier 等待的两种编码——挂起式等待 ↔ 非阻塞 try/test + 显式自旋 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/midchain_stage_wait](cute-dsl/midchain_stage_wait.md) | 一条 MMA 链跨两个半深度 stage 时，把第二个 stage 的等待放到链中间，让已发出的 MMA 盖住等待 | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | gain | untested |
| [cute-dsl/mma_operand_source_verify](cute-dsl/mma_operand_source_verify.md) | 从 SASS 静态确认 WGMMA 的 A 操作数到底来自寄存器（RS）还是共享内存（SS） | compute | method | tensor-core | reg-pressure, smem-conflict, spill | sm_90a | static | untested |
| [cute-dsl/per_slot_landing_depth](cute-dsl/per_slot_landing_depth.md) | 同一个 smem 落地区里，只给「full 等待后立刻被读」的操作数流加一级 stage 深度，其余保持 1 级 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/persistent_tile_loop_ring_continuity](cute-dsl/persistent_tile_loop_ring_continuity.md) | 每 SM 一个常驻 CTA 按静态表走多个 tile，mbarrier ring 跨 tile 不复位，下一 tile 的操作数在本 tile 的供给环内提前发出 | compute | technique | async-pipeline | sync-stall | yes | gain | untested |
| [cute-dsl/pipeline_runtime_subring](cute-dsl/pipeline_runtime_subring.md) | 把「所有 consumer 挂在同一个 arrive 计数上」的 TMA 流水拆成每个 warpgroup 一条独立子环，用运行期下标切 barrier 子区间 | compute | technique | async-pipeline | sync-stall | yes | static | untested |
| [cute-dsl/ring_depth_lever](cute-dsl/ring_depth_lever.md) | 手搭 mbarrier 环的「深度」旋钮——改哪一行、smem 账怎么算、怎么验证、什么时候根本没用 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cute-dsl/s2g_bulk_reduce](cute-dsl/s2g_bulk_reduce.md) | 用 `cp.reduce.async.bulk` 把一整块共享内存原子地**加**到全局内存（每 CTA 一条指令代替每线程 atomicAdd） | overhead | technique | — | multi-launch | yes | mixed | untested |
| [cute-dsl/softmax_segment_ilp](cute-dsl/softmax_segment_ilp.md) | 行最大/行求和这类逐元素段里，哪些改写真能改变 SASS 和耗时（`fmax`、宽字读标志），哪些白改 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |
| [cute-dsl/stsm_transpose_exchange](cute-dsl/stsm_transpose_exchange.md) | 上游 MMA 的 C 片段写进 smem 给下游 MMA 当操作数且需要转置时，把转置放在写侧（转置版 `stmatrix`） | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/tma_multicast_cluster](cute-dsl/tma_multicast_cluster.md) | cluster launch + TMA multicast——簇内每个 CTA 只取 1/N，由 TMA 单元广播到全簇的 smem，同一份数据的 gmem 读量降到 1/N | overhead | technique | async-pipeline, cluster, tensor-core | — | sm_90a | static | untested |
| [cute-dsl/tma_store_epilogue](cute-dsl/tma_store_epilogue.md) | 张量核 kernel 的输出端——C 片段经 `stmatrix` 写进 swizzle 的 smem 环，fence 后由一个 warp 用 TMA store 整 tile 写回 gmem | compute | technique | async-pipeline, tensor-core | smem-conflict, spill, sync-stall | sm_90a | gain | untested |
| [cute-dsl/warp_mma_f16](cute-dsl/warp_mma_f16.md) | 单 warp 的 fp16/bf16 张量核乘法（`mma.sync` m16n8k8 / m16n8k16），含链式 MMA 的寄存器内衔接 | compute | starter | — | smem-conflict | yes | static | untested |
| [cute-dsl/warp_specialization](cute-dsl/warp_specialization.md) | producer/consumer warpgroup 分工，用 `setmaxnreg` 在 CTA 内挪寄存器预算 | compute | diagnostic | tensor-core | reg-pressure, spill | sm_90a | neutral | untested |
| [cute-dsl/wg_exchange_face_mbarrier](cute-dsl/wg_exchange_face_mbarrier.md) | 同一 CTA 内 warpgroup 之间的交换面，每级一对 full/empty mbarrier，主循环里没有 CTA 级 barrier | compute | diagnostic | async-pipeline, tensor-core | sync-stall | sm_90a | neutral | untested |
| [cute-dsl/wgmma_backedge_pending_group](cute-dsl/wgmma_backedge_pending_group.md) | 在飞的 wgmma 组跨过动态循环回边时 ptxas 把整个函数的 HGMMA 串行化——指纹、验收与安全写法 | compute | technique | async-pipeline, tensor-core | spill, sync-stall | sm_90a | mixed | untested |
| [cute-dsl/wgmma_cfrag_publish_stsm](cute-dsl/wgmma_cfrag_publish_stsm.md) | WGMMA 的 fp32 累加器（64×N）经逐元素段后打包成 bf16，用 4 条 STSM 发布到 smem 交接面 | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/wgmma_deferred_wait](cute-dsl/wgmma_deferred_wait.md) | WGMMA 的 commit/wait 阶梯，把逐元素段藏进还在飞的 GEMM 里 | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | mixed | untested |
| [cute-dsl/wgmma_desc_uniform](cute-dsl/wgmma_desc_uniform.md) | 让 WGMMA 的 smem 操作数 descriptor 留在 uniform 寄存器（UR）里，不占每线程寄存器配额 | compute | diagnostic | tensor-core | reg-pressure, spill | sm_90a | neutral | untested |
| [cute-dsl/wgmma_interleave](cute-dsl/wgmma_interleave.md) | 同一 warpgroup 里两组互相依赖的 WGMMA 交错在飞（分级 `wait_group` + 跨迭代携带的寄存器 fragment） | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | static | untested |
| [cute-dsl/wgmma_mn_major_operand](cute-dsl/wgmma_mn_major_operand.md) | MN-major 的 WGMMA smem 操作数——一次分配，按 k-major 写，用转置视图按 MN-major 读 | compute | technique | tensor-core | — | sm_90a | static | untested |
| [cute-dsl/wgmma_ss_min_gemm](cute-dsl/wgmma_ss_min_gemm.md) | 不带 TMA / mbarrier 的最小 bf16 WGMMA SS GEMM（含 swizzled smem 布局的构造） | compute | starter | — | — | sm_90a | static | untested |
| [cute-dsl/wgmma_tma_mbarrier](cute-dsl/wgmma_tma_mbarrier.md) | TMA load → mbarrier 流水 → WGMMA SS 主循环的最小可运行路径 | compute | starter | — | sync-stall | sm_90a | static | untested |

## gemm

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/cp_async_bulk_1d_mbarrier_gather](cuda-cpp/cp_async_bulk_1d_mbarrier_gather.md) | 不用 tensor map 的 1D bulk 异步拷贝，按索引表逐行 gather 进 mbarrier 记账的 smem 环 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | static | untested |
| [cuda-cpp/cp_async_bulk_s2s_cluster_exchange](cuda-cpp/cp_async_bulk_s2s_cluster_exchange.md) | 把一段 smem 用 bulk 异步拷贝整体搬进 cluster 内另一个 CTA 的 smem（对端 mbarrier 记账） | compute | technique | async-pipeline, cluster | smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/cta_pair_consumer_peek](cuda-cpp/cta_pair_consumer_peek.md) | `mbarrier.try_wait` 式的非阻塞 peek 只在「后面确实还有一次等待」时才发 | compute | technique | cluster | sync-stall | partial | gain | untested |
| [cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment](cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment.md) | 相邻两个 f32 用一条 `cvt.rn.bf16x2.f32` 直接打成一个 32 位字 | compute | technique | — | slow-math | partial | static | untested |
| [cuda-cpp/elect_one](cuda-cpp/elect_one.md) | 用 `elect.sync` 选出唯一线程去发「每 CTA / 每 warp 只能发一次」的指令 | compute | technique | — | sync-stall | yes | static | untested |
| [cuda-cpp/ldg_issue_pin_structural_fence](cuda-cpp/ldg_issue_pin_structural_fence.md) | 全局读直接喂 `mma.sync` 时用结构性栅栏钉住 `LDG`；稳态批次先量提前量，别硬钉 | compute, memory | technique | — | load-sink, reg-pressure, spill | idea-only | mixed | untested |
| [cuda-cpp/ldg_prologue_mov_cctl](cuda-cpp/ldg_prologue_mov_cctl.md) | 越界行用地址钳位代替「谓词读 + 清零」，去掉读之前的一串清零指令 | memory | technique | — | load-sink | idea-only | static | untested |
| [cuda-cpp/load_cache_hint_dirty_l2](cuda-cpp/load_cache_hint_dirty_l2.md) | 读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写 | memory | technique | — | load-loop | yes | gain | confirmed |
| [cuda-cpp/mbarrier_ring_rolled_loop](cuda-cpp/mbarrier_ring_rolled_loop.md) | S 槽 mbarrier 环的生产者/消费者循环——保持滚动（`#pragma unroll 1` + 运行时 stage/phase）还是让编译器展开 | compute | technique | async-pipeline | branch-loop, slow-math, sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_ring_unrolled_const_addr](cuda-cpp/mbarrier_ring_unrolled_const_addr.md) | 把 S 槽 mbarrier 环的生产者按 S 手工展开，stage 变编译期常量，barrier/槽地址折成「基址+立即数」 | compute | diagnostic | async-pipeline | branch-loop, sync-stall | partial | neutral | untested |
| [cuda-cpp/mbarrier_try_wait_fastpath_layout](cuda-cpp/mbarrier_try_wait_fastpath_layout.md) | 识别 ptxas 给 mbarrier 等待的重试块选的三种布局，并说明不必手写「快路径」 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cuda-cpp/mbarrier_wait_encoding](cuda-cpp/mbarrier_wait_encoding.md) | mbarrier 等待的三种编码（带 hint 的 try_wait / 无 hint 的 try_wait / test_wait 自旋）怎么选 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_wait_scope](cuda-cpp/mbarrier_wait_scope.md) | 按 barrier 逐个选 mbarrier wait/arrive 的 `.sem.scope`，别让 cluster 作用域的 acquire 把 L1 冲掉 | compute | technique | async-pipeline | sync-stall | partial | mixed | untested |
| [cuda-cpp/merge_face_lds128_read_map](cuda-cpp/merge_face_lds128_read_map.md) | lane-major 写入（每 lane 8 B）、换线程映射后一次读 16 B 的 smem 交换面，怎么算并消掉读侧 bank 冲突 | compute | technique | — | smem-conflict | yes | mixed | untested |
| [cuda-cpp/mma_sync_hmma_run_register_feed](cuda-cpp/mma_sync_hmma_run_register_feed.md) | 寄存器喂数的 `mma.sync`（`HMMA.16816.F32`）串在 SASS 里为什么长那样——累加器距离、A 四元组落位与 `MOV`、展开与滚动 | compute | diagnostic | tensor-core | — | partial | neutral | untested |
| [cuda-cpp/pipeline_tma_producer_try_acquire_lookahead](cuda-cpp/pipeline_tma_producer_try_acquire_lookahead.md) | TMA / bulk 生产者发完一拍后，用 `test_wait` 提前探一次下一拍要等的 empty，探到就跳过阻塞等待 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/pipeline_tma_umma_stage_count](cuda-cpp/pipeline_tma_umma_stage_count.md) | 操作数环的深度 S 该多深——加深到饱和为止，不是越深越好；以及每 CTA 的 smem 上限 | compute | technique | async-pipeline, tensor-core | sync-stall | partial | gain | untested |
| [cuda-cpp/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128](cuda-cpp/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md) | 16 位交换面用 `ldmatrix.x4.trans` / `stmatrix.x4` 整块读写，代替逐元素 `LDS.U16` / `STS.U16` | compute | technique | async-pipeline, tensor-core | smem-conflict | partial | static | untested |
| [cuda-cpp/smem_sw64_row_face_store_width](cuda-cpp/smem_sw64_row_face_store_width.md) | lane = 行、行距 64 B 的 `SWIZZLE_64B` 暂存面，每个 lane 每次要写满 16 B，逐字窄写是 4 路 bank 冲突 | compute | technique | tensor-core | smem-conflict | yes | mixed | untested |
| [cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store](cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store.md) | 结果从寄存器 → 转 bf16 → 带 swizzle 映像的 smem 暂存面 → `fence.proxy.async` → 会合 → TMA store → bulk group 记账 | compute | technique | async-pipeline, tensor-core | smem-conflict, sync-stall | partial | mixed | untested |
| [cuda-cpp/teardown_subset_rendezvous_early_exit](cuda-cpp/teardown_subset_rendezvous_early_exit.md) | 收尾的会合只让相关的 warp 参加（具名 barrier 计数只覆盖子集），其余角色做完自己的事直接退出 | compute | technique | async-pipeline | sync-stall | idea-only | static | untested |
| [cuda-cpp/tma_3d_operand_box_2cta](cuda-cpp/tma_3d_operand_box_2cta.md) | 一个 stage 沿连续维跨 n 个 SW128 原子时，把连续维切成 `(64, n)` 的 rank-3 map，一条 `UTMALDG.3D` 搬完 | compute | diagnostic | async-pipeline, cluster, tensor-core | — | partial | neutral | untested |
| [cuda-cpp/tma_flat_restage_box_rank](cuda-cpp/tma_flat_restage_box_rank.md) | TMA 的 box 每维最多 256 个元素，更长的连续段拆成两维 `(256, run/256)`，地址函数不变、描述符多一维 | compute | technique | async-pipeline | — | yes | static | untested |
| [cuda-cpp/tma_param_desc_inline_ptx](cuda-cpp/tma_param_desc_inline_ptx.md) | 内联 PTX 发 tensor-map TMA 时，`[tmap]` 直接取 `__grid_constant__` kernel 参数的地址，省掉 gmem 拷贝和 tensormap fence | compute | technique | async-pipeline | — | yes | static | untested |
| [cuda-cpp/tma_refill_post_wait_hoist](cuda-cpp/tma_refill_post_wait_hoist.md) | TMA producer 把下一拍的地址 / 坐标 / tx 字节数在 empty wait 之前算好，并用空的 `asm volatile("" : "+r"(v))` 钉住，防止编译器把它们沉回 wait 之后 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cuda-cpp/tmem_chunk_e4m3_quant_chain](cuda-cpp/tmem_chunk_e4m3_quant_chain.md) | 分块「amax → UE8M0 scale 字节 → e4m3 打包 → 宽写」链里，用三条整数指令代替 `div.rn.f32` 算 scale，让整段变成无分支直线代码 | compute, memory | technique | tensor-core | branch-loop, load-sink, slow-math | partial | mixed | untested |
| [cuda-cpp/tmem_ld_epilogue_issue_order](cuda-cpp/tmem_ld_epilogue_issue_order.md) | 分块 epilogue 里「读回 / 转换 / `st.shared` / `fence.proxy.async` / 会合 / TMA store」的硬顺序边，以及源码重排在 SASS 里到底留下什么 | compute, memory | diagnostic | tensor-core | load-sink, sync-stall | partial | neutral | untested |
| [cuda-cpp/tmem_wide_readback_stsm_mn_box](cuda-cpp/tmem_wide_readback_stsm_mn_box.md) | 累加器 → bf16 → 每 warp 私有的暂存盒时，用 `stmatrix.trans` 一条指令写 4 个 8×8 矩阵，代替逐元素 `st.shared.u16` | compute | technique | tensor-core | smem-conflict | partial | static | untested |
| [cuda-cpp/umma_issue_chain_precomputed_desc](cuda-cpp/umma_issue_chain_precomputed_desc.md) | mbarrier 环形流水的消费循环按环深 S（或 lcm(S, P)）展开，让 stage 号、barrier 地址、phase 变成编译期常量，去掉每拍的 `% S` 除法 | compute | technique | tensor-core | branch-loop, slow-math, sync-stall | idea-only | mixed | untested |
| [cuda-cpp/umma_issue_form](cuda-cpp/umma_issue_form.md) | 单线程发射角色怎么选出那一个线程——`lane == 0` 分支 vs `elect.sync`，以及它在 SASS 和发射节奏上的差别 | compute | technique | tensor-core | branch-loop, sync-stall | partial | mixed | untested |
| [cuda-cpp/umma_mainloop_wrap_segment_issue_floor](cuda-cpp/umma_mainloop_wrap_segment_issue_floor.md) | 只夹住 wait 的 `%clock64` 打点法，把消费 warp 每拍的时间拆成「等待」和「wrap 段」，判断瓶颈是喂数还是发射 | compute | method | tensor-core | sync-stall | idea-only | neutral | untested |
| [cuda-cpp/umma_smem_operand_sts128_publish](cuda-cpp/umma_smem_operand_sts128_publish.md) | 寄存器里算出来的 bf16 MMA 操作数，用手写 `st.shared.v4` 写成与 TMA `SWIZZLE_128B` 逐字节相同的 smem 面，再经 `fence.proxy.async` 发布给 MMA | compute | technique | tensor-core | — | idea-only | static | untested |
| [cuda-cpp/warp_specialization](cuda-cpp/warp_specialization.md) | 用 `setmaxnreg` 在 warpgroup 之间按角色重新分配寄存器，让重角色不 spill | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/cfrag_elementwise_fastpath](cute-dsl/cfrag_elementwise_fastpath.md) | WGMMA 累加器上的逐元素段压到每元素 1 FFMA + 1 EX2 + 0.5 F2FP | compute, memory | diagnostic | tensor-core | load-sink, slow-math | sm_90a | neutral | untested |
| [cute-dsl/cfrag_epilogue_stmatrix](cute-dsl/cfrag_epilogue_stmatrix.md) | WGMMA fp32 累加器降成 fp16，用 `stmatrix.x4` 无冲突写进 swizzle SMEM 再 TMA store | compute | technique | tensor-core | smem-conflict, spill | sm_90a | static | untested |
| [cute-dsl/cfrag_fused_pack_liveness](cute-dsl/cfrag_fused_pack_liveness.md) | C-fragment 逐元素段的寄存器记账，以及 N 轴广播标量改成每 warp 取一次 + `shfl` 广播 | compute | diagnostic | tensor-core | reg-pressure, smem-conflict, spill | sm_90a | neutral | untested |
| [cute-dsl/cp_async](cute-dsl/cp_async.md) | 按运行时行号把整行从 gmem 异步搬进 smem（`cp.async` / `LDGSTS`），不经寄存器 | compute, memory | starter | — | load-sink, smem-conflict | yes | mixed | untested |
| [cute-dsl/cp_async_mbarrier_ring](cute-dsl/cp_async_mbarrier_ring.md) | `cp.async` 落地后由硬件直接 arrive 到 mbarrier，生产者不阻塞、整个环深同时在途 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | mixed | untested |
| [cute-dsl/fixed_container_tile_loop](cute-dsl/fixed_container_tile_loop.md) | 寄存器工作集在 tile 循环外只建一次、逐 tile 覆写，使峰值等于各容器之和 | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/flat_tv_r2s_cfrag](cute-dsl/flat_tv_r2s_cfrag.md) | 用平坦 smem 布局 + 平坦 TV copy 把 WGMMA 的 C 片段以每线程一条 128-bit STS、零 bank 冲突写入共享内存 | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/handoff_sync_choice](cute-dsl/handoff_sync_choice.md) | producer→consumer 的流式供给用 mbarrier 逐 stage 流水，全员会合的 NamedBarrier 只留给一次性交接 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/ldmatrix_stmatrix](cute-dsl/ldmatrix_stmatrix.md) | 16-bit smem 面与 MMA 片段之间只用 `ldmatrix` / `stmatrix`（LDSM / STSM）搬运，不逐元素 LDS/STS | compute | technique | tensor-core | smem-conflict, spill | yes | mixed | untested |
| [cute-dsl/ldmatrix_wideK_conflict_free_face](cute-dsl/ldmatrix_wideK_conflict_free_face.md) | 宽 K 的 16-bit 操作数面用 K_SW128 swizzle（或奇数倍 16 B 行距）使 `ldmatrix` 每个相位无 bank 冲突 | compute | technique | tensor-core | smem-conflict | yes | mixed | untested |
| [cute-dsl/mbarrier_wait_encoding](cute-dsl/mbarrier_wait_encoding.md) | mbarrier 等待的两种编码——挂起式等待 ↔ 非阻塞 try/test + 显式自旋 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/midchain_stage_wait](cute-dsl/midchain_stage_wait.md) | 一条 MMA 链跨两个半深度 stage 时，把第二个 stage 的等待放到链中间，让已发出的 MMA 盖住等待 | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | gain | untested |
| [cute-dsl/mma_operand_source_verify](cute-dsl/mma_operand_source_verify.md) | 从 SASS 静态确认 WGMMA 的 A 操作数到底来自寄存器（RS）还是共享内存（SS） | compute | method | tensor-core | reg-pressure, smem-conflict, spill | sm_90a | static | untested |
| [cute-dsl/mma_sync_subtile_broadcast_splitk](cute-dsl/mma_sync_subtile_broadcast_splitk.md) | warp 级 `mma.sync` 喂不足 16 行的操作数用 stride-0 广播视图；warp 对的 split-K 部分和经 smem 两道 barrier 归并 | compute | starter | — | smem-conflict, sync-stall | yes | static | untested |
| [cute-dsl/per_slot_landing_depth](cute-dsl/per_slot_landing_depth.md) | 同一个 smem 落地区里，只给「full 等待后立刻被读」的操作数流加一级 stage 深度，其余保持 1 级 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cute-dsl/persistent_tile_loop_ring_continuity](cute-dsl/persistent_tile_loop_ring_continuity.md) | 每 SM 一个常驻 CTA 按静态表走多个 tile，mbarrier ring 跨 tile 不复位，下一 tile 的操作数在本 tile 的供给环内提前发出 | compute | technique | async-pipeline | sync-stall | yes | gain | untested |
| [cute-dsl/pipeline_runtime_subring](cute-dsl/pipeline_runtime_subring.md) | 把「所有 consumer 挂在同一个 arrive 计数上」的 TMA 流水拆成每个 warpgroup 一条独立子环，用运行期下标切 barrier 子区间 | compute | technique | async-pipeline | sync-stall | yes | static | untested |
| [cute-dsl/ring_depth_lever](cute-dsl/ring_depth_lever.md) | 手搭 mbarrier 环的「深度」旋钮——改哪一行、smem 账怎么算、怎么验证、什么时候根本没用 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cute-dsl/s2g_bulk_reduce](cute-dsl/s2g_bulk_reduce.md) | 用 `cp.reduce.async.bulk` 把一整块共享内存原子地**加**到全局内存（每 CTA 一条指令代替每线程 atomicAdd） | overhead | technique | — | multi-launch | yes | mixed | untested |
| [cute-dsl/stsm_transpose_exchange](cute-dsl/stsm_transpose_exchange.md) | 上游 MMA 的 C 片段写进 smem 给下游 MMA 当操作数且需要转置时，把转置放在写侧（转置版 `stmatrix`） | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/tma_im2col](cute-dsl/tma_im2col.md) | SM90 TMA 的 im2col 模式——硬件做滑窗 gather，越界位置由 TMA 单元直接填 0 | compute | technique | async-pipeline | smem-conflict, sync-stall | yes | static | untested |
| [cute-dsl/tma_multicast_cluster](cute-dsl/tma_multicast_cluster.md) | cluster launch + TMA multicast——簇内每个 CTA 只取 1/N，由 TMA 单元广播到全簇的 smem，同一份数据的 gmem 读量降到 1/N | overhead | technique | async-pipeline, cluster, tensor-core | — | sm_90a | static | untested |
| [cute-dsl/tma_ndim_oob_zerofill](cute-dsl/tma_ndim_oob_zerofill.md) | 多维 TMA `.tile` 描述符逐轴越界填零——滑窗的 halo 交给硬件，consumer 不写 mask | compute | technique | async-pipeline | smem-conflict, sync-stall | yes | static | untested |
| [cute-dsl/tma_store_epilogue](cute-dsl/tma_store_epilogue.md) | 张量核 kernel 的输出端——C 片段经 `stmatrix` 写进 swizzle 的 smem 环，fence 后由一个 warp 用 TMA store 整 tile 写回 gmem | compute | technique | async-pipeline, tensor-core | smem-conflict, spill, sync-stall | sm_90a | gain | untested |
| [cute-dsl/tri_inverse_block_doubling](cute-dsl/tri_inverse_block_doubling.md) | 64×64 单位下三角块在 16-bit smem 面上就地求逆——对角 8×8 前代 + `mma.sync` 块倍增 8→16→32→64 | compute, memory | technique | tensor-core | load-sink, reg-pressure, smem-conflict, spill | yes | gain | untested |
| [cute-dsl/warp_mma_f16](cute-dsl/warp_mma_f16.md) | 单 warp 的 fp16/bf16 张量核乘法（`mma.sync` m16n8k8 / m16n8k16），含链式 MMA 的寄存器内衔接 | compute | starter | — | smem-conflict | yes | static | untested |
| [cute-dsl/warp_specialization](cute-dsl/warp_specialization.md) | producer/consumer warpgroup 分工，用 `setmaxnreg` 在 CTA 内挪寄存器预算 | compute | diagnostic | tensor-core | reg-pressure, spill | sm_90a | neutral | untested |
| [cute-dsl/wg_exchange_face_mbarrier](cute-dsl/wg_exchange_face_mbarrier.md) | 同一 CTA 内 warpgroup 之间的交换面，每级一对 full/empty mbarrier，主循环里没有 CTA 级 barrier | compute | diagnostic | async-pipeline, tensor-core | sync-stall | sm_90a | neutral | untested |
| [cute-dsl/wgmma_backedge_pending_group](cute-dsl/wgmma_backedge_pending_group.md) | 在飞的 wgmma 组跨过动态循环回边时 ptxas 把整个函数的 HGMMA 串行化——指纹、验收与安全写法 | compute | technique | async-pipeline, tensor-core | spill, sync-stall | sm_90a | mixed | untested |
| [cute-dsl/wgmma_cfrag_publish_stsm](cute-dsl/wgmma_cfrag_publish_stsm.md) | WGMMA 的 fp32 累加器（64×N）经逐元素段后打包成 bf16，用 4 条 STSM 发布到 smem 交接面 | compute | technique | tensor-core | smem-conflict | sm_90a | static | untested |
| [cute-dsl/wgmma_deferred_wait](cute-dsl/wgmma_deferred_wait.md) | WGMMA 的 commit/wait 阶梯，把逐元素段藏进还在飞的 GEMM 里 | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | mixed | untested |
| [cute-dsl/wgmma_desc_uniform](cute-dsl/wgmma_desc_uniform.md) | 让 WGMMA 的 smem 操作数 descriptor 留在 uniform 寄存器（UR）里，不占每线程寄存器配额 | compute | diagnostic | tensor-core | reg-pressure, spill | sm_90a | neutral | untested |
| [cute-dsl/wgmma_interleave](cute-dsl/wgmma_interleave.md) | 同一 warpgroup 里两组互相依赖的 WGMMA 交错在飞（分级 `wait_group` + 跨迭代携带的寄存器 fragment） | compute | technique | async-pipeline, tensor-core | sync-stall | sm_90a | static | untested |
| [cute-dsl/wgmma_mn_major_operand](cute-dsl/wgmma_mn_major_operand.md) | MN-major 的 WGMMA smem 操作数——一次分配，按 k-major 写，用转置视图按 MN-major 读 | compute | technique | tensor-core | — | sm_90a | static | untested |
| [cute-dsl/wgmma_ss_min_gemm](cute-dsl/wgmma_ss_min_gemm.md) | 不带 TMA / mbarrier 的最小 bf16 WGMMA SS GEMM（含 swizzled smem 布局的构造） | compute | starter | — | — | sm_90a | static | untested |
| [cute-dsl/wgmma_tma_mbarrier](cute-dsl/wgmma_tma_mbarrier.md) | TMA load → mbarrier 流水 → WGMMA SS 主循环的最小可运行路径 | compute | starter | — | sync-stall | sm_90a | static | untested |

## fp8-quant

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment](cuda-cpp/cvt_f32x2_bf16x2_pack_into_r2t_fragment.md) | 相邻两个 f32 用一条 `cvt.rn.bf16x2.f32` 直接打成一个 32 位字 | compute | technique | — | slow-math | partial | static | untested |
| [cuda-cpp/mufu_f2fp_ffma2_issue_overlap](cuda-cpp/mufu_f2fp_ffma2_issue_overlap.md) | `MUFU.EX2`、`F2FP` 打包、`FFMA2` 三类指令每条占多少发射周期、依赖延迟多长、两两混发是否互相挤占——只是账本，不是杠杆 | compute | diagnostic | — | slow-math | partial | neutral | untested |
| [cuda-cpp/rmem_bf16_widen_transient](cuda-cpp/rmem_bf16_widen_transient.md) | bf16→f32 加宽要「每次使用处现加宽」，阻止编译器合并/外提加宽而常驻 f32 副本 | compute | diagnostic | — | reg-pressure, spill | yes | neutral | untested |
| [cuda-cpp/smem_sw64_row_face_store_width](cuda-cpp/smem_sw64_row_face_store_width.md) | lane = 行、行距 64 B 的 `SWIZZLE_64B` 暂存面，每个 lane 每次要写满 16 B，逐字窄写是 4 路 bank 冲突 | compute | technique | tensor-core | smem-conflict | yes | mixed | untested |
| [cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store](cuda-cpp/tcgen05_epilogue_t2r_stsm_tma_store.md) | 结果从寄存器 → 转 bf16 → 带 swizzle 映像的 smem 暂存面 → `fence.proxy.async` → 会合 → TMA store → bulk group 记账 | compute | technique | async-pipeline, tensor-core | smem-conflict, sync-stall | partial | mixed | untested |
| [cuda-cpp/tmem_chunk_e4m3_quant_chain](cuda-cpp/tmem_chunk_e4m3_quant_chain.md) | 分块「amax → UE8M0 scale 字节 → e4m3 打包 → 宽写」链里，用三条整数指令代替 `div.rn.f32` 算 scale，让整段变成无分支直线代码 | compute, memory | technique | tensor-core | branch-loop, load-sink, slow-math | partial | mixed | untested |
| [cuda-cpp/umma_smem_operand_sts128_publish](cuda-cpp/umma_smem_operand_sts128_publish.md) | 寄存器里算出来的 bf16 MMA 操作数，用手写 `st.shared.v4` 写成与 TMA `SWIZZLE_128B` 逐字节相同的 smem 面，再经 `fence.proxy.async` 发布给 MMA | compute | technique | tensor-core | — | idea-only | static | untested |
| [cuda-cpp/warp_specialization](cuda-cpp/warp_specialization.md) | 用 `setmaxnreg` 在 warpgroup 之间按角色重新分配寄存器，让重角色不 spill | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/pipeline_runtime_subring](cute-dsl/pipeline_runtime_subring.md) | 把「所有 consumer 挂在同一个 arrive 计数上」的 TMA 流水拆成每个 warpgroup 一条独立子环，用运行期下标切 barrier 子区间 | compute | technique | async-pipeline | sync-stall | yes | static | untested |

## any

| 技巧 | 做什么 | 瓶颈类型 | 角色 | 前提 | profile 症状 | SM90 | 上游证据 | H20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [cuda-cpp/branch_free_select_mask](cuda-cpp/branch_free_select_mask.md) | 逐列有效位用 select 写，不要把位转成 float 再乘加 | compute | technique | — | slow-math | yes | mixed | untested |
| [cuda-cpp/branchfree_masked_elementwise_pass](cuda-cpp/branchfree_masked_elementwise_pass.md) | 带 mask 的逐元素段——smem 标量读移到条件外、对乘积做 select、只依赖标量的因子链写在等待之前 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cluster_xchg_transport_ladder](cuda-cpp/cluster_xchg_transport_ladder.md) | cluster 内每个 CTA 交换一个 f32 的四种 DSMEM 传输写法、约束和 SASS 形态 | compute | technique | cluster | smem-conflict, sync-stall | yes | mixed | untested |
| [cuda-cpp/cp_async_bulk_1d_mbarrier_gather](cuda-cpp/cp_async_bulk_1d_mbarrier_gather.md) | 不用 tensor map 的 1D bulk 异步拷贝，按索引表逐行 gather 进 mbarrier 记账的 smem 环 | compute, memory | technique | async-pipeline | load-sink, sync-stall | yes | static | untested |
| [cuda-cpp/cp_async_bulk_s2s_cluster_exchange](cuda-cpp/cp_async_bulk_s2s_cluster_exchange.md) | 把一段 smem 用 bulk 异步拷贝整体搬进 cluster 内另一个 CTA 的 smem（对端 mbarrier 记账） | compute | technique | async-pipeline, cluster | smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/cta_pair_consumer_peek](cuda-cpp/cta_pair_consumer_peek.md) | `mbarrier.try_wait` 式的非阻塞 peek 只在「后面确实还有一次等待」时才发 | compute | technique | cluster | sync-stall | partial | gain | untested |
| [cuda-cpp/elect_one](cuda-cpp/elect_one.md) | 用 `elect.sync` 选出唯一线程去发「每 CTA / 每 warp 只能发一次」的指令 | compute | technique | — | sync-stall | yes | static | untested |
| [cuda-cpp/fill_gpu_one_shot_chunks](cuda-cpp/fill_gpu_one_shot_chunks.md) | 读和逻辑上的行解耦，用一次性的小 block 铺满 GPU | memory | technique | — | load-loop | yes | mixed | limited |
| [cuda-cpp/launch_identity_stamp](cuda-cpp/launch_identity_stamp.md) | 让 kernel 自己报告「跑的是哪个模板实例、以什么配置 launch 的」 | overhead | method | — | — | yes | static | untested |
| [cuda-cpp/ldg_issue_order_pin](cuda-cpp/ldg_issue_order_pin.md) | 把第一批 `LDG` 全部钉在第一个浮点消费者之前（依赖令牌 / 单趟循环） | memory | technique | — | load-sink | yes | static | limited |
| [cuda-cpp/ldg_issue_pin_structural_fence](cuda-cpp/ldg_issue_pin_structural_fence.md) | 全局读直接喂 `mma.sync` 时用结构性栅栏钉住 `LDG`；稳态批次先量提前量，别硬钉 | compute, memory | technique | — | load-sink, reg-pressure, spill | idea-only | mixed | untested |
| [cuda-cpp/ldg_prologue_mov_cctl](cuda-cpp/ldg_prologue_mov_cctl.md) | 越界行用地址钳位代替「谓词读 + 清零」，去掉读之前的一串清零指令 | memory | technique | — | load-sink | idea-only | static | untested |
| [cuda-cpp/load_cache_hint_dirty_l2](cuda-cpp/load_cache_hint_dirty_l2.md) | 读用 `ld.global.L1::no_allocate`，避开脏 L2 的回写 | memory | technique | — | load-loop | yes | gain | confirmed |
| [cuda-cpp/mbarrier_helpers](cuda-cpp/mbarrier_helpers.md) | 其它技巧页里用到的 mbarrier / bulk copy 辅助函数的定义 | any | helper | — | — | yes | static | untested |
| [cuda-cpp/mbarrier_ring_rolled_loop](cuda-cpp/mbarrier_ring_rolled_loop.md) | S 槽 mbarrier 环的生产者/消费者循环——保持滚动（`#pragma unroll 1` + 运行时 stage/phase）还是让编译器展开 | compute | technique | async-pipeline | branch-loop, slow-math, sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_ring_unrolled_const_addr](cuda-cpp/mbarrier_ring_unrolled_const_addr.md) | 把 S 槽 mbarrier 环的生产者按 S 手工展开，stage 变编译期常量，barrier/槽地址折成「基址+立即数」 | compute | diagnostic | async-pipeline | branch-loop, sync-stall | partial | neutral | untested |
| [cuda-cpp/mbarrier_try_wait_fastpath_layout](cuda-cpp/mbarrier_try_wait_fastpath_layout.md) | 识别 ptxas 给 mbarrier 等待的重试块选的三种布局，并说明不必手写「快路径」 | compute | diagnostic | async-pipeline | sync-stall | yes | neutral | untested |
| [cuda-cpp/mbarrier_wait_encoding](cuda-cpp/mbarrier_wait_encoding.md) | mbarrier 等待的三种编码（带 hint 的 try_wait / 无 hint 的 try_wait / test_wait 自旋）怎么选 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/mbarrier_wait_scope](cuda-cpp/mbarrier_wait_scope.md) | 按 barrier 逐个选 mbarrier wait/arrive 的 `.sem.scope`，别让 cluster 作用域的 acquire 把 L1 冲掉 | compute | technique | async-pipeline | sync-stall | partial | mixed | untested |
| [cuda-cpp/merge_face_lds128_read_map](cuda-cpp/merge_face_lds128_read_map.md) | lane-major 写入（每 lane 8 B）、换线程映射后一次读 16 B 的 smem 交换面，怎么算并消掉读侧 bank 冲突 | compute | technique | — | smem-conflict | yes | mixed | untested |
| [cuda-cpp/pdl_griddepcontrol_launch](cuda-cpp/pdl_griddepcontrol_launch.md) | 同一 stream 上连续两个 kernel 用 `griddepcontrol` 交接（PDL），让后一个的 launch 间隙藏进前一个的尾部 | overhead | technique | — | multi-launch | yes | gain | limited |
| [cuda-cpp/pipeline_tma_producer_try_acquire_lookahead](cuda-cpp/pipeline_tma_producer_try_acquire_lookahead.md) | TMA / bulk 生产者发完一拍后，用 `test_wait` 提前探一次下一拍要等的 empty，探到就跳过阻塞等待 | compute | technique | async-pipeline | sync-stall | yes | mixed | untested |
| [cuda-cpp/pipeline_tma_umma_stage_count](cuda-cpp/pipeline_tma_umma_stage_count.md) | 操作数环的深度 S 该多深——加深到饱和为止，不是越深越好；以及每 CTA 的 smem 上限 | compute | technique | async-pipeline, tensor-core | sync-stall | partial | gain | untested |
| [cuda-cpp/post_wait_gather_single_trip](cuda-cpp/post_wait_gather_single_trip.md) | 依赖等待之后的 gather，把每块的 33 个相互独立的 load 作为一批发出，只付一次内存往返 | memory | technique | — | load-sink | yes | mixed | untested |
| [cuda-cpp/reg_chain_latency_vs_issue](cuda-cpp/reg_chain_latency_vs_issue.md) | 线程内寄存器归约链，拆多累加器之前先算账——是「依赖深度 × 延迟」受限，还是「指令条数 ÷ 发射速率」受限 | any | method | — | — | idea-only | mixed | untested |
| [cuda-cpp/rmem_array_runtime_index_local_frame](cuda-cpp/rmem_array_runtime_index_local_frame.md) | 线程私有数组一旦用运行时下标读写就整个落进局部栈帧，两种改法把 STACK 清零 | compute | technique | — | spill | yes | static | untested |
| [cuda-cpp/smem_shared_window_lds_addressing](cuda-cpp/smem_shared_window_lds_addressing.md) | 动态共享内存的基址不要经 `uintptr_t` 对齐，否则读写退化成通用寻址 `LD.E` / `ST.E` | compute, memory | technique | — | load-sink, smem-conflict | yes | gain | untested |
| [cuda-cpp/softmax_segment_ilp](cuda-cpp/softmax_segment_ilp.md) | 具名 barrier 交接段里的三个 SASS 事实——`bar.arrive` 不是寄存器调度的栅栏、三目 max 不是 `FMNMX`、字节标志要整块读 | compute | technique | — | slow-math, smem-conflict, sync-stall | yes | static | untested |
| [cuda-cpp/strided_loop_static_trip_guard](cuda-cpp/strided_loop_static_trip_guard.md) | 「线程不够就多绕几圈」的循环，用编译期圈数 + 运行时 guard 得到直线 SASS | compute | technique | — | branch-loop | yes | mixed | untested |
| [cuda-cpp/teardown_subset_rendezvous_early_exit](cuda-cpp/teardown_subset_rendezvous_early_exit.md) | 收尾的会合只让相关的 warp 参加（具名 barrier 计数只覆盖子集），其余角色做完自己的事直接退出 | compute | technique | async-pipeline | sync-stall | idea-only | static | untested |
| [cuda-cpp/tma_param_desc_inline_ptx](cuda-cpp/tma_param_desc_inline_ptx.md) | 内联 PTX 发 tensor-map TMA 时，`[tmap]` 直接取 `__grid_constant__` kernel 参数的地址，省掉 gmem 拷贝和 tensormap fence | compute | technique | async-pipeline | — | yes | static | untested |
| [cuda-cpp/warp_specialization](cuda-cpp/warp_specialization.md) | 用 `setmaxnreg` 在 warpgroup 之间按角色重新分配寄存器，让重角色不 spill | compute | technique | tensor-core | reg-pressure, spill | sm_90a | static | untested |
| [cute-dsl/elect_one](cute-dsl/elect_one.md) | 每个 warp 恰好选一个线程去发「只能单线程发」的指令（PTX `elect.sync`） | compute, overhead | technique | — | sync-stall | yes | static | untested |
| [cute-dsl/ew_segment_latency_schedule](cute-dsl/ew_segment_latency_schedule.md) | 逐元素段在等自己的依赖时，靠寄存器余量和「在途宽度」而不是源码顺序来填延迟 | compute | technique | — | reg-pressure, slow-math | yes | mixed | untested |
| [cute-dsl/guard_predicate_issue_distance](cute-dsl/guard_predicate_issue_distance.md) | 主循环内前向守卫分支的谓词若依赖本次迭代才取的长延迟值，把这次取数挪到上一迭代 | memory | technique | — | load-sink | yes | static | untested |
| [cute-dsl/ptx_escape](cute-dsl/ptx_escape.md) | DSL 没封装的 PTX 指令 / 修饰符，用 `llvm.inline_asm` 直接发射，并用 SASS 助记符计数确认真的发出去了 | any | method | — | — | yes | static | untested |
| [cute-dsl/ptx_sass_census_criteria](cute-dsl/ptx_sass_census_criteria.md) | 用 PTX/SASS 指令计数验证「机制确实落到指令里」时，别把计数工具的错当成 kernel 的错 | any | method | — | — | yes | static | untested |
| [cute-dsl/tri_forward_subst_shfl](cute-dsl/tri_forward_subst_shfl.md) | 小三角块的串行前代——每 lane 用 `LDS.128` 常驻自己那一行，`SHFL.IDX` 广播打包字，依赖链上只剩 FFMA/FSEL | compute, memory | diagnostic | — | load-sink, slow-math, smem-conflict | yes | neutral | untested |
| [cute-dsl/uniform_reg_budget](cute-dsl/uniform_reg_budget.md) | 把地址/簿记这类 warp 内不变的整数量留在 uniform 寄存器（`UR*`）里，不占每线程寄存器配额 | compute | technique | — | reg-pressure, spill | yes | static | untested |
| [cute-dsl/warp_specialization](cute-dsl/warp_specialization.md) | producer/consumer warpgroup 分工，用 `setmaxnreg` 在 CTA 内挪寄存器预算 | compute | diagnostic | tensor-core | reg-pressure, spill | sm_90a | neutral | untested |

