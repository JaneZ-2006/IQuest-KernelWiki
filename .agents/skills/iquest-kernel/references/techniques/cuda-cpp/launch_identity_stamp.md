<!-- tags: launch, any; symptoms: none; sm90: yes; evidence: static; bound: overhead; role: method; needs: none; h20: untested -->
# launch_identity_stamp：让 kernel 自己报告「跑的是哪个模板实例、以什么配置 launch 的」

**适用** 模板化 kernel + 主机侧运行时分派 + `cudaLaunchKernelEx` 的 cluster / 动态 smem 配置。这是**插桩配方，不是性能杠杆**；顺带给出 cluster launch 的主机侧写法和 cluster 特殊寄存器的语义。
**SM90** 可用：`%cluster_*` / `%nclusterid` / `%dynamic_smem_size` 特殊寄存器和 `cudaLaunchKernelEx` 的 cluster 属性是 Hopper 起就有的（`SREG` 宏在本仓库 CUDA 12.8 `-arch=sm_90a` 下能汇编，只编译）；读数来自 sm_100，sm_90 上要重读。

## 症状
- A/B 两个变体读数「几乎完全一样」，怀疑分派到了同一个模板实例。
- 改了 stage 数、tile 形状、cluster 形状或动态 smem 字节，想确认真的生效。
- 写 cluster kernel 时分不清哪个寄存器是「cluster 个数」、哪个是「cluster 形状」。

## 做法
每个 CTA 把**编译进可执行体的常量**和 **launch 时的特殊寄存器**写进一张主机预填 −1 的 gmem 小表，主机逐格对比期望表。
```cpp
#define SREG(name, out) asm volatile("mov.u32 %0, %%" name ";" : "=r"(out))

template <int VARIANT, int STAGES>              // stamp compile-time constants: they are hard-coded in the executable, not intentions passed in
__global__ void __launch_bounds__(128) k_stamp(int* tab) {   // tab: [ROWS, 16], prefilled -1 by the host
  extern __shared__ __align__(16) unsigned char dsmem[];
  if (threadIdx.x != 0) return;
  uint32_t ncx, ntx, cnx, cny, cnz, cnr, crank, nclx, ncly, nclz, dyn;
  SREG("nctaid.x", ncx);  SREG("ntid.x", ntx);
  SREG("cluster_nctaid.x", cnx); SREG("cluster_nctaid.y", cny); SREG("cluster_nctaid.z", cnz); // cluster shape
  SREG("cluster_nctarank", cnr);                 // CTAs per cluster
  SREG("cluster_ctarank", crank);                // this CTA's rank within the cluster
  SREG("nclusterid.x", nclx); SREG("nclusterid.y", ncly); SREG("nclusterid.z", nclz);           // number of clusters
  SREG("dynamic_smem_size", dyn);                // dynamic smem bytes of this launch
  const int lin = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
  int* r = tab + lin * 16;                       // one row per linear CTA id: rows never written stay -1 = grid assertion
  r[0] = VARIANT; r[1] = STAGES; r[2] = (int)ncx; r[3] = (int)ntx;
  r[4] = (int)cnx; r[5] = (int)cny; r[6] = (int)cnz; r[7] = (int)cnr; r[8] = (int)crank;
  r[9] = (int)nclx; r[10] = (int)ncly; r[11] = (int)nclz; r[12] = (int)dyn; r[13] = 0x5EED;
}

// host: cluster + dynamic smem launch
auto kern = k_stamp<1, 7>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);  // > 48 KiB must be enabled first
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(1, 96, 1); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 65536; cfg.stream = 0;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 8; attr[0].val.clusterDim.z = 1;
cfg.attrs = attr; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, kern, tab_ptr);
```

## 判据
主机逐格比较：grid 内每行等于期望值，多出来的行仍是 −1（表比 grid 多留几行）；拿一个变体的输出去比另一个变体的期望表必须判为不符——证明这张表有区分力。

## 上游数字
没有计时认证（不是性能杠杆）。B200（sm_100）读数：grid (1,96,1)、cluster (1,8,1) 时 `%cluster_nctaid` = (1,8,1)、`%nclusterid` = (1,12,1)、`%cluster_nctarank` = 8；grid (60,1,1)、cluster (2,1,1) 时 `%cluster_nctaid` = (2,1,1)、`%nclusterid` = (30,1,1)。`%dynamic_smem_size` 精确等于 launch 的 `dynamicSmemBytes`：读到 65536、40960，未对齐的 1000 B 也读回 1000。

## 陷阱
1. `%nclusterid` 是「cluster 个数」，`%cluster_nctaid` 是「cluster 形状」，两者只差一个词，弄反会把 8 读成 12。`%cluster_ctarank` 在 cluster 内按线性顺序编号。
2. 盖章要用模板参数 / `constexpr`，不要用运行时传入的参数（那只反映主机的意图）。
3. 动态 smem 超过 48 KiB 必须先 `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, n)`，否则 launch 失败。cluster launch 要求 grid 每一维能被 cluster 形状整除，且 cluster 形状只能经 `cudaLaunchKernelEx` 的 `cudaLaunchAttributeClusterDimension`（或编译期 `__cluster_dims__`）给出，`<<<>>>` 语法没有这个参数。
4. 计时运行不要盖章：用模板开关（`if constexpr (STAMP)`）编译掉；提交版本里不应留着。

来源：ForgeKernel `hw_kb/cuda/sm100/launch_identity_stamp.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（5 项契约全部 PROBE PASS，探针未随发布附带）；是插桩配方，不是性能杠杆。
