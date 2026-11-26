<!-- tags: reduction, gemm, attention, gather-select; symptoms: multi-launch; sm90: yes; evidence: mixed; bound: overhead; role: technique; needs: none; h20: untested -->
# s2g_bulk_reduce：用 `cp.reduce.async.bulk` 把一整块共享内存原子地**加**到全局内存（每 CTA 一条指令代替每线程 atomicAdd）

**适用** 多个 CTA 的 fp32 / bf16 部分和要累加进**同一段 gmem**（split-K、多 CTA 共用累加区、行级 scatter-add），且 gmem 侧必须是累加而不是覆盖。只有一个写者时用普通 store，不用它。
**SM90** 可用：条目引 PTX ISA，非 tensor 形式 `cp.reduce.async.bulk` 自 PTX ISA 8.0 / SM_90 起可用，`.op={.add,.min,.max,.inc,.dec,.and,.or,.xor}`。

## 症状
- SASS 里成片的 `RED.E.ADD.F32`（逐线程标量原子加），而没有 `UBLKRED.G.S.ADD.F32.RN`。字节量相同，差别在**发射次数**，按写字节数验收看不出来。
- 为了把部分和合并，额外多了一个事后求和 kernel 和中间张量。

## 做法
非 tensor 形式：裸地址 + 字节数，无描述符、无 swizzle 约束，按线性字节序把 smem 加到 gmem。条目的 PTX 原文：

```
cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32  [dstMem], [srcMem], size;
cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [$0], [$1], $2;
cp.async.bulk.commit_group;
cp.async.bulk.wait_group.read 0;
```

CUDA C++ 内联写法（非条目原文；已用 CUDA 12.8 `nvcc -arch=sm_90a` 编译，SASS 出现 `UBLKRED.G.S.ADD.F32.RN` / `UBLKRED.G.S.ADD.BF16.RN`）：

```cpp
uint32_t s = (uint32_t)__cvta_generic_to_shared(stage);   // smem 窗口地址，32 位
uint32_t nbytes = 16384;                                  // 16 的倍数
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
             :: "l"(dst), "r"(s), "r"(nbytes) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
```

完整顺序（条目，DSL 记法）：`STS → fence_proxy(async_shared, shared_cta) → barrier → [单线程] reduce + commit_group + wait_group.read → barrier`。fence 一步条目只给了 DSL 写法 `cute.arch.fence_proxy(cute.arch.ProxyKind.async_shared, space=cute.arch.SharedSpace.shared_cta)`，未给 PTX 拼写。

大量发射时（每行一条 `UBLKRED`）：
- **按 warp/线程分摊**：每行恰好由一个线程发一次，各线程自己 `commit_group`、自己 `wait_group.read`；不要一个线程串行发全部。
- **无效行用指令谓词挡，不用分支**（条目 asm 体）：`setp.ge.s32 p, $3, 0;` 然后 `@p cp.reduce.async.bulk...`。
- 目标行号在链头一次性读完，不要每条 reduce 前读一个。
- 目标块不连续（行内连续、行间有跨度）时只能一行一条：例中每行 128 bf16 = 256 B，64 行 = 64 条。

## 判据
- `cuobjdump -sass`：出现 `UBLKRED.G.S.ADD.F32.RN`（或 `.BF16.RN`），`RED.E.ADD.F32` 消失；一条指令覆盖 `size` 字节。
- 正确性用「任意求和顺序都精确」的值（如全是 < 2^24 的整数）验证；常数预填充以确认是 ADD 而非覆盖；同一输入重复 launch 查竞态。

## 上游数字
- bf16 逐行累加落地：gate window 0.9766 → 0.9593 ms（−1.77%），是「reduce 接口 + staging 重排 + 删掉事后求和 kernel（5 次 launch → 3 次）」之和，不是指令本身的价格；同时 `spill_st` 非零，未分离，条目标 [UNVERIFIED-BOUNDARY]。
- 别名已死 smem 槽的版本：0.7422 → 0.7258 ms（−2.21%），跨作业读数、在噪声带边缘，条目明言是足迹认证而非定价。硬件型号条目未写。

## 陷阱
- **单线程发射**：它是逐线程指令，多个线程发 = 加多次，数值静默翻倍。用 `if tidx == 0`。
- `size` 为 16 的倍数，两端地址 16 字节对齐；违反不报错，数据静默错。16-bit 浮点必须带 `.noftz`。
- 复用 staging 要两步：`wait_group.read` 只让发射线程知道源已读完，之后还要一个 barrier 才能让别的线程覆盖；kernel 退出前至少等完在途的组。
- 逐元素是 `.relaxed.gpu` 原子加，跨 CTA 无序，浮点求和顺序不确定；目标必须预先清零；staging 的字节序必须就是 gmem 顺序，不能把 swizzle 过的面直接喂进去。
- 本地编译检查中，谓词形式在 CUDA 12.8 的 SASS 里仍有 `@!P1 BRA` 绕过发射块，与条目「相邻 `UBLKRED` 间无 BRA」的说法不一致，需在目标工具链上重读。

来源：ForgeKernel `hw_kb/cutedsl/sm90/s2g_bulk_reduce.md`（Apache-2.0）。条目的认证状态：f32 形式由 GPU 认证探针通过（8 个 CTA × 64×64 fp32 槽累加到同一块）；大量发射五项由两个探针认证（`PROBE PASS` 15/15、11/11）；bf16 形式 `PROBE PASS max_diff=0.0` 且有 KEEP 评测；探针均未随发布；条目未注明 DSL 版本，并称 DSL 的 tensor reduce 变体 `CopyReduceBulkTensorTileS2GOp` 六种写法都在 `cute.compile` 内崩溃。
