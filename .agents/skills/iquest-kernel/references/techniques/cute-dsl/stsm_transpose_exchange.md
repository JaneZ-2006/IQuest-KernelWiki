<!-- tags: gemm, attention; symptoms: smem-conflict; sm90: sm_90a; evidence: static; bound: compute; role: technique; needs: tensor-core; h20: untested -->
# stsm_transpose_exchange：上游 MMA 的 C 片段写进 smem 给下游 MMA 当操作数且需要转置时，把转置放在写侧（转置版 `stmatrix`）

**适用** 两级矩阵乘之间的 smem 交接面：上游产出 `(M, N)` 的 C 片段，下游把它当操作数且「下游的 K 维 = 上游的 M 维」，读侧是 MMA 描述符直接读（没有 LDS）。
**SM90** 需 sm_90a：`stmatrix` 本身是 sm_90 指令，但条目的读侧是 WGMMA 描述符操作数；条目在 sm90 树上认证。

## 症状
- 转置被塞进读视图（`cute.composition` 做成 MN-major），数值全对、`max_diff == 0`，但共享内存访问量明显偏高而 bank conflict 反而更低（零冲突 + 高访问量 = 逆着 swizzle 纹理访问）。条目用 NCU 计数器识别这一点，无计数器时只能靠下面的静态判据。
- SASS 里是 `STSM.16.M88.4`（非转置）而交接面需要 M 维连续。
- 只改了 `StMatrix8x8x16bOp` 的 flag，SASS 指令没变；或改后 `cute.copy` 报每线程值个数不匹配。

## 做法
核心事实：**转置成员不转置逻辑矩阵**，`face[m, n]` 在两个成员下读回完全相同；它只改变 smem 里**哪一维连续**（字节序和下游描述符的 major mode）。连续维是物理属性，`composition` 改不了，只能在分配 + 选成员时定。

一个 `LayoutEnum` 驱动四处，漏一处就不一致：

```
E = COL_MAJOR  ->  StMatrix8x8x16bOp(True,  4)  ->  PTX  stmatrix…x4.trans…  ->  SASS  STSM.16.MT88.4
                  + MN_SW* atom + order=(1,0)  ->  the face's M mode is contiguous
E = ROW_MAJOR  ->  StMatrix8x8x16bOp(False, 4)  ->  PTX  stmatrix…x4 (no .trans) ->  SASS  STSM.16.M88.4
                  + K_SW*  atom + order=(0,1)  ->  the face's N mode is contiguous
```

```python
E = LayoutEnum.COL_MAJOR        # m-major C => the face's M mode is contiguous => transposing member
contig = M if E.is_m_major_c() else N
face_atom = warpgroup.make_smem_layout_atom(
    sm90_utils.get_smem_layout_atom(E, F16, contig), F16)
face_order = (1, 0) if E.is_m_major_c() else (0, 1)
face_layout = cute.tile_to_shape(face_atom, (M, N), order=face_order)

store_op = sm90_utils.get_smem_store_op(E, elem_ty_d=F16, elem_ty_acc=F32)
atom_c = cute.make_copy_atom(
    cute.nvgpu.warp.StMatrix8x8x16bOp(E.is_m_major_c(), 4), F16)
r2s = cute.make_tiled_copy_S(
    store_op, cute.make_tiled_copy_C_atom(atom_c, mma_p))
```

写完后必须 `cute.arch.fence_view_async_shared()` + `cute.arch.sync_threads()`，再让下游以 **K-major** 操作数读同一块 `MemRange`。条目的 PTX 拼写中间有省略号，手写 CUDA C++ 时的完整 `stmatrix` 拼写未由条目给出、未确认。

## 判据
- 数 PTX 里的 `stmatrix`：转置成员每条都带 `.trans`，非转置的没有，**两种成员的条数应相等**。SASS 名：`STSM.16.MT88.4`（转置）/ `STSM.16.M88.4`（非转置）：`nvdisasm -c d/*.cubin | grep -cE 'STSM\.16\.MT88'`。
- 只看 `max_diff` 对这个选择结构性失明（两成员数值逐格相同）。
- 诊断顺序：先用「非转置成员 + n-major 面」跑同一 kernel 体做对照，只改那一个枚举；对照通过才怀疑成员/朝向。

## 上游数字
没有计时认证。条目只给指纹和静态判据，不给访问量公式或阈值。

## 陷阱
- **两处调用、一个双射**：指令由传给 `make_tiled_copy_S` 的 store op 发出，`make_tiled_copy_C_atom` 的 atom 只管寄存器侧分组。只改后者 ⇒ 指令完全不变（静默无效）；只改前者 ⇒ 编译或 `cute.copy` 报错。两处要喂同一个枚举。
- `tile_to_shape` 的 `order` 要随朝向翻转；`get_smem_layout_atom` 的第三个参数是「连续维」的元素数，朝向翻转时也要换（m-major 用 M，n-major 用 N）。填错会静默选到另一档 swizzle（1024 bit → SW128 / 512 → SW64 / 256 → SW32 / 其它 → INTER），不报错。
- `num_matrices` 只能是 1 / 2 / 4，`get_smem_store_op` 恒用 4；16-bit 输出恒走 stmatrix，非 16-bit 才退化成 `CopyUniversalOp`。
- 换成员不需要在别处「转回来」，也修不了任何数值 bug；漏掉 fence + barrier 的表现是不报错、结果为 0 或垃圾。

来源：ForgeKernel `hw_kb/cutedsl/sm90/stsm_transpose_exchange.md`（Apache-2.0）。条目的认证状态：✅ Verified，GPU 探针 `PROBE PASS max_diff=0.0`，四条合同全过（探针未随发布）；`num_matrices != 4`、`StMatrix16x8x8bOp`、`LdMatrix8x8x16bOp` 未认证；机制取自 nvidia-cutlass-dsl 4.4.2 源码。
