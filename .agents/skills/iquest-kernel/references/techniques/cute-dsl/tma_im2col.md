<!-- tags: stencil, gemm; symptoms: smem-conflict, sync-stall; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# tma_im2col：SM90 TMA 的 im2col 模式——硬件做滑窗 gather，越界位置由 TMA 单元直接填 0

**适用** 从 N 维张量按**滑动窗口**取 tile 喂给张量核（卷积类 implicit GEMM），窗口会越界且越界处应为 0。
**SM90** 可用：是 `cp.async.bulk.tensor` 的 im2col 变体，描述符种类为 `Im2ColTmaLoadEnum.sm_90`；但条目明言 **nvidia-cutlass-dsl ≥ 4.6 才能表达**，4.4.2 的 `atom_tma_partition` 拒绝 im2col atom（试过 10 种构造都被拒，无绕法）。更老的版本用 `tma_ndim_oob_zerofill`。

## 症状
已经在用 `.tile` TMA，但为了表达滑窗退化成下面之一：
- 把窗口拆成 tap，每个 tap 用 `cute.domain_offset` 平移后各发一次普通 TMA，再在 **consumer 侧把越界行 mask 成 0**（主循环里多一次 smem 写和一次汇合）；
- 预先在 gmem 里把源张量物化成展开矩阵（多一遍读写 + 数倍内存）。

## 做法
硬件在搬运时完成：

```
dst[m, (c, s, r)]  =  src[ n, h(m)*stride_h + r*dil_h + lower_corner_h,
                              w(m)*stride_w + s*dil_w + lower_corner_w, c ]
```

源张量必须排成 rank-2 `((W,H,D,N), C)`：空间维**逆序**（W 最内），batch 在 mode 0 最外，通道单独一维且 stride==1。几何编码（条目 4.6.0.dev0 认证路径）：

```python
mA = cute.group_modes(mA_whnc, 0, 3)              # ((W,H,N), C)
tma_atom, tma_tensor = make_im2col_tma_atom(
    cpasync.CopyBulkTensorTileG2SOp(), mA, smem_layout_1stage, (BM, BK),
    lower_corner_whd  = (-pad_w, -pad_h),
    upper_corner_whd  = (pad_w - (S-1)*dil_w, pad_h - (R-1)*dil_h),
    lower_padding_whd = (pad_w, pad_h),
    upper_padding_whd = (pad_w, pad_h),
    stride_whd        = (stride_w, stride_h),
    lower_srt         = (0, 0),
    stride_srt        = (dil_w, dil_h),
)
```

```
output length = (input length + upper_corner - lower_corner - 1) / stride_whd + 1
window taps   = 1 + (upper_padding - upper_corner) / stride_srt      # when stride_srt > 0
```

`make_im2col_tma_atom` 是条目自写的辅助函数，内部调 `_cute_nvgpu_ir.atom_make_non_exec_im2col_tma_load`，七个几何元组用 `cute_core._pack_int_tuple` 打包，`cta_v_map` 建在 `cute.product_each(gmem_tensor.shape)` 上。mbarrier 握手、`expect_tx` 字节数（仍按单 stage 的 smem 字节）与 `.tile` 完全相同。CUTLASS C++ 对应物：`include/cute/atom/copy_traits_sm90_im2col.hpp` 的 `make_tma_atom_im2col`。4.6 另有官方前端 `CopyBulkTensorIm2ColG2S{,Multicast}{Op,Trait,NonExecTrait}`，条目称未在 GPU 上认证。

## 判据
- 端到端：带 padding 的 3×3 gather 在 **consumer 不写任何 mask** 的情况下与参考逐元素一致。
- 返回的坐标张量形状是**展开后**的 `((q,p,n), (c,s,r))`，不是源张量形状；`BK == C` 时一个 k-tile 正好一个 tap，`k = c + C*s + C*S*r`。

## 上游数字
没有计时认证。H100、nvidia-cutlass-dsl 4.6.0.dev0 上的正确性认证：描述符 + partition PASS；恒等描述符端到端 `max_diff=0.0`；带 padding 的 3×3 gather `max_diff=0.0`，参考点中 21.0% 是硬件填零的 halo。

## 陷阱
- **corner 与 padding 是两回事**：`*_corner_whd` 进描述符用于寻址，可为负；`*_padding_whd` 只参与 tap 数公式，必须 ≥ 0，要填真实 pad 值。
- 取值有硬上限，超了静默出错：padding 在 1/2/3 个空间维时上限分别为 65536 / 256 / 16；corner 有符号，范围 `[-2^(16/S_dims-1), 2^(16/S_dims-1) - 1]`。
- 打包用错（按 C++ 类型名用 `_pack_stride`）不是抛异常而是 **SIGSEGV**，`try/except` 接不住。
- consumer 侧不要再加「保险」mask，否则把省下的 smem 写和汇合全还回去。multicast 分支（`Im2ColTmaLoadEnum.sm_90_multicast`）未在 GPU 上认证。

来源：ForgeKernel `hw_kb/cutedsl/sm90/tma_im2col.md`（Apache-2.0）。条目的认证状态：H100 上用 nvidia-cutlass-dsl 4.6.0.dev0 的 GPU 探针三级全部 PASS（探针未随发布）；4.4.2 无法表达此路径；官方前端与 multicast 未认证；「先固定 M 或 K 再传 rank-2 操作数」的写法未认证。
