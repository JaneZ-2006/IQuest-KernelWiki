<!-- tags: gemm, attention, stencil, any; symptoms: none; sm90: yes; evidence: static; bound: compute; role: technique; needs: async-pipeline; h20: untested -->
# tma_param_desc_inline_ptx：内联 PTX 发 tensor-map TMA 时，`[tmap]` 直接取 `__grid_constant__` kernel 参数的地址，省掉 gmem 拷贝和 tensormap fence

**适用** 用内联 PTX 写 `cp.async.bulk.tensor`（TMA 多维搬运）的 kernel，且描述符在 launch 前就定好、整个 launch 期间不变。
**SM90** 可用：`cp.async.bulk.tensor`、`prefetch.tensormap`、`fence.proxy.tensormap`、`__grid_constant__` 都是 Hopper 就有的；但条目的 PTX/SASS 读数是在 sm_100 上观测的，sm_90 上需重读。

## 症状

- 源码里有 `fence.proxy.tensormap::generic.acquire.gpu`，而描述符其实在 launch 前就固定了（多一次拷贝、多一个 fence）。
- 或者：TMA kernel 一 launch 就报 `an illegal memory access was encountered`，PTX 里有 `st.local` ×8 和 `cvta.local`——参数没加 `__grid_constant__`，描述符被拷到了 local 内存，TMA 拿到的是 local 地址。

## 做法

tensor-map 操作数是位于 `.param` / `.const` / `.global` 状态空间的 128 B 对象的 **generic 地址**。把主机编码好的 `CUtensorMap` 按值作为 `const __grid_constant__` 参数传入，`&tm` 就是这个地址，不需要 proxy fence。

```cpp
#include <cuda.h>
extern "C" __global__ void k(const __grid_constant__ CUtensorMap tm /* must be const + __grid_constant__ */, ...) {
  const uint64_t tmap = reinterpret_cast<uint64_t>(&tm);     // PTX: mov.u64 + cvta.param.u64
  if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(tmap) : "memory");  // optional
  // ... mbarrier init / arm ...
  // cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [dst], [%tmap, {c0, c1}], [mbar];
}
// host: CUtensorMap tm; cuTensorMapEncodeTiled(&tm, ...); k<<<g, b, smem>>>(tm, ...);   // passed by value

// Control: descriptor in gmem (use only when it must be rewritten on the device)
extern "C" __global__ void k_gmem(const CUtensorMap* tmg, ...) {
  if (threadIdx.x == 0)
    asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(tmg) : "memory");
  // afterwards [tmap] = (uint64_t)tmg
}
```

gmem 路线（`cudaMemcpy` 描述符到显存 + acquire fence）只在描述符要在设备上改写（`tensormap.replace`）或每个 CTA 一份时才用。

注意：这条依赖 `<cuda.h>` 和主机侧 `cuTensorMapEncodeTiled`（Driver API）。评测平台实测（2026-11-22）：`<cuda.h>` 通过白名单，但直接调用该函数会在加载 `.so` 时报 `undefined symbol`，模拟赛里用 `dlopen("libcuda.so.1")` + `dlsym` 取函数指针能成功（写法见 `mbarrier_helpers` 页），但这只是模拟赛观察：FAQ 74 的头文件名单没有 `<dlfcn.h>`，主办方也没有确认这种调用方式，**官方确认前不要用于正式提交**。正式提交需要 TMA 时，用不需要描述符的 `cp.async.bulk`（一维 bulk 拷贝 + mbarrier），或由 CuTe DSL 生成描述符。

## 判据

看 PTX（`nvcc -ptx`），条目的 probe 读数：
- 参数路线：`fence.proxy.tensormap` 0 处，`cvta.param` 1 处，`prefetch.tensormap` 1 处。
- gmem 路线：`fence.proxy.tensormap` 1 处，`cvta.param` 0 处。
- SASS：gmem 路线多一条 `UTMACCTL.IV` 和一条 `UTMACMDFLUSH`；参数路线只有 prefetch 的 `UTMACCTL.PF`。

## 上游数字

没有计时认证。只有正确性：参数地址（`ctrl2d`）与 gmem 拷贝 + acquire fence（`gmemdesc`）两个 cell 落下的字节逐位相同，`PROBE PASS max_diff=0.0`（sm_100 上的 CUDA 模式 probe）。

## 陷阱

1. 不加 `__grid_constant__`，对普通按值参数取地址会被编译器拷到 local 内存，`&tm` 变成 local 地址 → launch 报 illegal memory access。
2. `__grid_constant__` 要求参数带 `const`，kernel 内不能写它。
3. 两条路线不要混用：换成参数地址后，把 gmem 槽、拷贝和 tensormap fence 一起删掉，按 PTX 计数验收。
4. 数值结果看不出硬件读的是哪一份描述符（两条路线逐位相同），只能靠 PTX 的定义链（`cvta.param`）和 fence 计数判断。

来源：ForgeKernel `hw_kb/cuda/sm100/tma_param_desc_inline_ptx.md`（Apache-2.0）。条目的认证状态：CUDA 模式 GPU probe 认证，`PROBE PASS max_diff=0.0`（`tma-ctrl2d`、`tma-gmemdesc`、`tma-ptx-param-desc`），probe 本身未随发布包提供；在 sm_100 上观测，未在 sm_90 上认证。
