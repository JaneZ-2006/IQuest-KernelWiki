<!-- tags: gemm, attention, reduction, any; symptoms: smem-conflict; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# merge_face_lds128_read_map：lane-major 写入（每 lane 8 B）、换线程映射后一次读 16 B 的 smem 交换面，怎么算并消掉读侧 bank 冲突

**适用** 多个 warp 把寄存器里的 fp32 片段按 lane 顺序落进 smem，同步后由**另一种线程映射**用 `ld.shared.v4.f32` 拼接（跨 warp 归约、转置、换归属）。
**SM90** 可用：只用普通 `st.shared` / `ld.shared` 向量形式和 smem bank 模型；读数是在上游 GPU 探针（sm_100 树）上取的，sm_90 上要重读。

## 症状
SASS 里读侧是 `LDS.128`、写侧是 `STS.64`；读地址写成 `row(t) * pitch + col(t)`，pitch 是 256 B 的整数倍，且 `t % 8` 落在 `row(t)` 上。数值完全正确，只在计时上显现（上游用 NCU 的 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 确认，我们没有 NCU）。

## 做法
机制：smem 访问按 phase 进行，每 phase 最多 128 B。`LDS.128` / `STS.128` = 4 phase × 8 线程，一个 phase 内 8 个 16 B 块的 `(addr/16) % 8` 两两不同（或同地址）才无冲突；无冲突 = 每条指令 4 个 wavefront，最坏 32。读侧映射 `t → (row = t % R, chunk = t / R)`、`addr = row*pitch_B + chunk*16` 时冲突度 = `gcd(pitch_B / 16, 8)`：pitch 256 B → 8 路；272 B → 无冲突。两种修法：行距加 16 B，或改读侧映射让一个 phase 沿行内连续地址展开。
```cpp
constexpr int P = 68;                                   // 64 = 自然 lane-major 长度；+4 = 16 B 填充
__shared__ __align__(16) float face[4 * 16 * P];
float* fw = face + warp * 16 * P;
for (int r = 0; r < 16; ++r)                            // 写侧：lane-major，8 B / lane
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(smem_u32(fw + r * P + 2 * lane)), "f"(a[r]), "f"(b[r]) : "memory");
__syncthreads();
const int row = t % 16, ch = t / 16;                    // 读侧：phase 内只变 row（P = 64 时 8 路冲突，P = 68 无冲突）
// const int row = t / 8, ch = t % 8;                   // 或：phase 沿行展开，P = 64 也无冲突
for (int ww = 0; ww < 4; ++ww)
  for (int h = 0; h < 2; ++h) {
    float4 x;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w)
                 : "r"(smem_u32(face + ww * 16 * P + row * P + (ch + 8 * h) * 4)));
    // consume x
  }
```
（4 个 warp、每 warp 16 行、128 个读线程；`smem_u32(p)` = `static_cast<uint32_t>(__cvta_generic_to_shared(p))`。）写侧半个 warp 写连续 128 B，行距怎么填都覆盖全部 32 个 bank，填充不会让写侧变贵。

## 判据
没有计数器时只能手算：对读侧每个 phase（相邻 8 个 t）列出 `(addr/16) % 8`，必须两两不同。SASS 里读侧仍是 `LDS.128`、写侧 `STS.64`，条数不变。再用同作业计时或 `%clock64` 夹住读段对比。

## 上游数字
上游 GPU 探针（CUDA 模式）：V0 = row 映射 P 64，V1 = row 映射 P 68，V2 = chunk 映射 P 64，4096 个值逐位相同。NCU：V0 读 wavefront 524288 / 读指令 16384 = 每条 32，`bankconf_ld` 458752；V1、V2 每条 4，`bankconf_ld` 0；写侧 `bankconf_st` 三者都是 0。`%clock64`（512 次 × 8 条 `ld.shared.v4`）：V0 / V1 = 6.31，V2 / V1 = 1.00。只是孤立读段的读数，没有整核计时。

## 陷阱
- 填充必须让 `pitch_B/16` 为奇数（模型推导，探针只测了 +0 和 +16 B）：+32 B → 2 路，+64 B → 4 路，+128 B → 仍是 8 路。
- 写侧和读侧的行距必须是**同一个常量**；只改一侧会读到相邻行，不报错。
- `ld.shared.v4` 的地址要 16 B 对齐：`P*4`、每 warp 面长度、列偏移都得是 16 的倍数。
- 改映射会改变每个线程拿到的元素，下游按线程归属写回的代码都要跟着改；填充只动地址，但面变大（每 warp 16×256 B → 16×272 B），与别的缓冲叠放时重查边界。

来源：ForgeKernel `hw_kb/cuda/sm100/merge_face_lds128_read_map.md`（Apache-2.0）。条目的认证状态：在 CUDA 模式 GPU 探针上重新认证（`PROBE PASS max_diff=0.0`，V0/V1/V2 三格）；机制与 CuTe DSL 树的同名条目相同，读数为重新采集。
