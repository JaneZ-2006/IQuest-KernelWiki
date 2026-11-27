<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# flat_tv_r2s_cfrag：用平坦 smem 布局 + 平坦 TV copy 把 WGMMA 的 C 片段以每线程一条 128-bit STS、零 bank 冲突写入共享内存

**适用** 一个 warpgroup 的 FP32 累加器片段（WGMMA C-frag）要落到 smem，再由同 kernel 的另一段代码（或后续 kernel）读回；两端必须共用同一布局。
**SM90** 需 sm_90a：C-frag 来自 WGMMA；「线程 t 写连续 4 个 fp32、相邻线程相距 16 字节」这个无冲突写法本身与 WGMMA 无关。

## 症状
- 用 `make_tiled_copy_C(atom, tiled_mma)`（WGMMA 原生分区）写行主序 `(slot_m, slot_d)` 的 smem：条目里 NCU 观察到约 50% 的 shared store 发生多路冲突（我们没有 NCU，只能从写法识别）。
- 退化写法：每个元素一条 32-bit STS，一条 128-bit 事务被拆成 4 条。
- SASS 里该处是成串的 32-bit `STS` 而不是 128-bit `STS`。

## 做法
放弃按 C-frag 原生 (m,d) 形状分区 smem，改用**平坦 `(slot_size, num_wg)` 布局 + 平坦 TV copy**，线程↔字节映射只依赖线性偏移。写端和读端实例化**完全相同**的 TV 双射，往返即恒等。约束：`(TILE_M * D) % NUM_WG == 0`，`slot_size % 4 == 0`。

```python
sdQacc_layout = cute.make_layout((slot_size, NUM_WG), stride=(1, slot_size))
ELEMS_128 = 128 // Float32.width        # = 4
r2s_tiled_copy = cute.make_tiled_copy_tv(
    cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32,
                        num_bits_per_copy=128),
    cute.make_layout((WG_THREADS, NUM_WG)),   # thread layout
    cute.make_layout(ELEMS_128),              # value layout = 4 contiguous fp32
)
# 写：C-frag -> flat smem
thr = r2s_tiled_copy.get_slice(tidx)
tdQ_smem = thr.partition_D(sdQacc)
tdQ_layout = cute.make_layout(tdQ_smem.shape)
tdQ_rmem   = cute.make_tensor(acc.iterator, tdQ_layout)   # linear reinterpret
cute.autovec_copy(tdQ_rmem, tdQ_smem)                     # 128-bit STS
cute.arch.fence_proxy(cute.arch.ProxyKind.async_shared,
                      space=cute.arch.SharedSpace.shared_cta)
cute.arch.barrier()                                       # read only after the write is visible
# 读：同一个 TV
s2r_thr = r2s_tiled_copy.get_slice(tidx)
tdQ_smem_r = s2r_thr.partition_S(sdQacc)
rdQ = cute.make_fragment_like(tdQ_smem_r, Float32)
cute.autovec_copy(tdQ_smem_r, rdQ)                        # 128-bit LDS
acc_back = cute.make_tensor(rdQ.iterator, acc.layout)
```

无冲突的原因：warp 内线程 `t` 的 STS 落在 fp32 偏移 `4*t … 4*t+3`，相邻线程相距 16 字节，32 个线程正好覆盖 32 个 bank。条目没有给出 CUDA C++ 写法。

## 判据
- GPU 往返探针：已知斜坡值（`acc[m,d]=m*D+d`）→ R2S → 用同一双射读回 → 与 numpy 比较，`max_diff==0` 才算双射成立。
- 条目没有给出 SASS 计数判据；按机制应是每线程每 4 个 fp32 一条 128-bit STS。

## 上游数字
- 原生分区写法的一个观察案例（NCU 读数）：11.6 路冲突，1210 万条 STS 中 51.8% 冲突；per-cell 32-bit 写法在同案例约 7270 万次残余 shared-store bank 冲突。
- 没有计时认证；认证的只是往返正确性。

## 陷阱
1. 两端的 thread-layout、val 个数、copy 类型只要有一处不同（一端 `make_tiled_copy_C`、另一端 `make_tiled_copy_tv`），字节序就乱，数值静默出错、不报错。
2. 不要对平坦布局 `.retile` 成 C-frag（rank 不匹配，报错或静默错位）；用 `cute.make_tensor(acc.iterator, cute.make_layout(tdQ_smem.shape))` 做线性重解释。
3. `autovec_copy` 要求 src/dst 都是静态形状；带问题规模动态维的 gmem 分区进不去（`ValueError: autovec_copy expects source and destination tensors to be statically shaped`）。循环/分支不变量（`tdQ_smem`、`tdQ_layout`）要提到 if/循环之前绑定。
4. WGMMA atom 的 M-mode 必须是 64；M=128 的 tile 用 `atom_layout_mnk=(2,1,1)`（2 个 warpgroup）叠出来，不能用 128 宽的 atom（`OpError: expects the M-mode to be 64, but got 128`）。

来源：ForgeKernel `hw_kb/cutedsl/sm90/flat_tv_r2s_cfrag.md`（Apache-2.0）。条目的认证状态：GPU 认证（✅ Verified），往返探针 `max_diff==0`；条目未注明 DSL 版本，冲突率数字是 NCU 观察值而非本条目的认证项。
