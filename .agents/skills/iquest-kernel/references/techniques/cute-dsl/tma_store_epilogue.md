<!-- tags: gemm, attention; symptoms: spill, smem-conflict, sync-stall; sm90: sm_90a; evidence: gain; bound: compute; role: technique; needs: tensor-core, async-pipeline; h20: untested -->
# tma_store_epilogue：张量核 kernel 的输出端——C 片段经 `stmatrix` 写进 swizzle 的 smem 环，fence 后由一个 warp 用 TMA store 整 tile 写回 gmem

**适用** 主循环用 WGMMA 把结果累加在寄存器里、需要把 C tile 写回 gmem 的 GEMM / 注意力 kernel；逐坐标标量 store 直写 gmem 已成尾部瓶颈时。
**SM90** 需 sm_90a：条目的数据源是 WGMMA 的 fp32 累加器片段；`stmatrix` → `fence_proxy(async_shared)` → TMA store（bulk async S2G）是条目所说的 SM90 标准路径，条目未单独说明这三者在不带 `a` 的 sm_90 下的可用性。

## 症状
- 输出端是逐元素标量 store；或经非 stmatrix 路径写 smem staging，写侧 bank conflict 高。
- 这条路径已经数值正确，但 SASS 里 `LDL`/`STL` 成对出现（staging 片段被复制成累加器的全尺寸副本）。
- TMA store 挂死（单 lane 发射）。

## 做法
r2s 三层构造，顺序固定：

```python
copy_atom_r2s = sm90_utils.sm90_get_smem_store_op(
    c_layout_enum, elem_ty_d=cutlass.Float16, elem_ty_acc=cutlass.Float32)
copy_atom_C = cute.make_copy_atom(
    cute.nvgpu.warp.StMatrix8x8x16bOp(c_layout_enum.is_m_major_c(), 4),
    cutlass.Float16)
tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
```

每个 epi 子块的固定八步（DSL 4.6.1 拼写）：

```python
tRS_rD_out.store(tRS_rD.load().to(cutlass.Float16))   # 1-2 取值 + 寄存器内降精度
if warp_idx == 0:
    tma_store_pipeline.producer_acquire()             # 3 wait_group(EPI_STAGE-1)
epilog_sync_barrier.arrive_and_wait()                 # 4
cute.copy(tiled_copy_r2s, tRS_rD_out, tRS_sD[(None, None, None, epi_buffer)])  # 5 stmatrix
cute.arch.fence_proxy("async.shared", space="cta")    # 6
epilog_sync_barrier.arrive_and_wait()                 # 7
if warp_idx == 0:                                     # 8 整个 warp 发射
    cute.copy(tma_atom_c, bSG_sD[(None, epi_buffer)], bSG_gD[(None, gmem_coord)])
    tma_store_pipeline.producer_commit()
# 循环后，所有线程：
tma_store_pipeline.producer_tail()
```

- **节流放在它保护的那次覆盖之前，而不是紧跟它排空的那次 store 之后**。`producer_acquire()` = `cp.async.bulk.wait_group.read num_stages-1`；挪到下一轮覆盖前，中间的工作（下一轮取值/降精度，persistent kernel 里是下一个 tile 的整个主循环）就在 store 排空的阴影里跑。无条件发射，不要写 `if epi_idx > 0`。
- **staging 必须是子块大小**：`size(staging) * num_epi == size(acc)`。`num_epi == 1` 时同样三行会分配出累加器的全尺寸 f32 副本 + f16 副本（每线程 `E + E/2` 个寄存器；128×128 tile / 256 线程 ⇒ `E = 64` ⇒ 96 个）。已有 f16 片段时直接 `tiled_copy_r2s.retile(rP)` 当源，staging 成本为 0。

## 判据
- PTX 里 `cp.async.bulk.wait_group` 的条数在挪动节流前后相同（条目：`after=5`、`deferred=5`，删掉节流的对照 `none=1`）；少了说明是删了而不是挪了。
- 稳态循环体 `LDL == STL == 0`。只看 `max_diff` 对 staging 成本结构性失明（两种形式数值逐位相同）。
- 负对照要真的出错：条目的无节流对照 `max_diff=2023`、11475192 个元素错。

## 上游数字
- 节流位置（132 CTA × 256 线程，128×128 fp16 C，子块 (128,32)×4，**环深 1**，CUTLASS-DSL 4.6.1，GPU 型号未写）：31 次计时，`deferred` 对 `after` 中位数 0.0694 vs 0.0737 ms，最小 0.0692 vs 0.0732 ms；两次独立复跑中位数比 1.0627 / 1.0648。环越深收益越窄，`num_stages=1` 收益最大。
- staging 面的 layout atom `K_INTER` → `K_SW128`：gate 0.23543 → 0.21981 ms（−6.63%），尽管 spill 从 0 回到每 tile 一次；静态上 `K_INTER` 为 0 `LDL` + 0 `STL`，`K_SW128` 为 5 + 5 / 24 B 栈帧。即 `spill == 0` 不是目标函数，先看 spill 落在每 tile 一次的边界段还是稳态循环体。

## 陷阱
- **proxy 顺序不能换**：漏 fence = TMA 读到旧数据；漏第一个 barrier = 只有 store warp 的写可见；漏第二个 = 下一轮 stmatrix 覆盖在途 TMA 还在读的 stage（静默数值错）。
- **TMA store 必须整个 warp 发射**（DSL 的 TMA copy atom 内部做 warp 级 elect）；`if tidx == 0:` 是 UB，GPU 挂死。用 `if warp_idx == K:`。
- `get_slice` 用的是 consumer 内部线程号（有 DMA warpgroup 时要减去）；NamedBarrier 的 `barrier_id` 从 1 起，两次 `arrive_and_wait` 必须由全部参与线程无分歧地执行。
- 不要绕开这套机制手写逐元素标量 store 进 swizzle 的 smem 再拼 TMA（条目记录该路线 12 轮未过认证）；`retile(源)` 与 `partition_D(目标)` 的 mode 结构不一致时用 `cute.make_tensor(rSrc.iterator, cute.make_layout(dst.shape))` 重建视图，并另行证明是双射。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tma_store_epilogue.md`（Apache-2.0）。条目的认证状态：主路径与节流位置由 GPU 探针认证（五条合同同轮通过，探针未随发布），拼写按 CUTLASS-DSL 4.6.1 校准（更早的拼写在该版本上已不能运行）；staging 寄存器成本一节「🟡 认证进行中」；layout atom 一条为 KEEP-certified，但其探针 PASS 证据来自更早的迭代。
