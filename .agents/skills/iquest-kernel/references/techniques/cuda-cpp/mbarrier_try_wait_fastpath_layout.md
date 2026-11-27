<!-- tags: gemm, attention, any; symptoms: sync-stall; sm90: yes; evidence: neutral; bound: compute; role: diagnostic; needs: async-pipeline; h20: untested -->
# mbarrier_try_wait_fastpath_layout：识别 ptxas 给 mbarrier 等待的重试块选的三种布局，并说明不必手写「快路径」

**适用** 任何用内联 PTX `mbarrier.try_wait` 的 kernel；读 SASS 时用来认等待点，不是性能杠杆。
**SM90** 可用：`mbarrier.try_wait / test_wait` 在 Hopper 上有；但三种布局和周期数是在 sm_100a（nvcc 13.1）上观察的，sm_90 上要重读 SASS。

## 症状
- 函数末尾 `EXIT` 之后还有带 `TRYWAIT` 的代码块：那是被外提的重试块，不是死代码。
- 源码里给等待手写了「先试一次、不成再自旋」的快路径。

| 布局 | SASS 形态 | 成功路径上的额外开销 |
|---|---|---|
| outlined | 直线代码里只有一条 `SYNCS.PHASECHK.TRANS64.TRYWAIT P0` + `@!P0 BRA <EXIT 之后>` | 0（一条不跳的谓词分支） |
| inline_forward | `TRYWAIT P0` → `@P0 BRA past` → 第二条 `TRYWAIT` → `@!P0 BRA <EXIT 之后>` | 一条**跳转**分支 |
| inline_backedge | 等待指令 + `@!P0 BRA <自身>` | 0，但原地自旋 |

## 做法
用最朴素的 try_wait 循环，ptxas 会自己外提重试块：
```cpp
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar))), "r"(parity) : "memory");
}
```
不要写下面这种手工快路径（实测落成 inline_forward）：
```
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@!P1 bra LAB_WAIT;\n"
"DONE:\n"
```
「等到完成」的循环用 try_wait，不要用 test_wait 自旋。

## 判据
`cuobjdump -sass`：在 `SYNCS.PHASECHK` 之后 6 条指令内找第一条带谓词的 `BRA`，目标在最后一个 `EXIT` 之后 = outlined，在等待点之前 = inline_backedge，介于两者之间 = inline_forward。带 hint 的循环 `NANOSLEEP.SYNCS` 也在 `EXIT` 之后的重试块里，要连函数尾一起数。

## 上游数字
B200、nvcc 13.1、每种写法一个单等待点 kernel，clock64 中位数（不阻塞：开始等 → 出结果 / 阻塞：对方 arrive → 出结果，cycles）：带 hint 的 label 循环 85 / 101；无 hint 的 asm 自循环 85 / 101；C++ `while (!try_wait_once(...)) {}` 86 / 102；手写快路径 90 / 106；test_wait 自循环 141.5 / 146；两个连续 C++ `while` 等待合计 130 / 146。各写法快路径只差 0–5 cycles，整核收益未认证。

## 陷阱
- 布局逐等待点决定，没有源码开关；同一段 PTX 在不同 kernel/位置可能不同，先看自己的 SASS。
- asm 里的 label 用 `{ }` 作用域隔离，同一等待函数多次内联才不重名（不要依赖 `%=`）。
- parity 用寄存器操作数，否则每个 phase 一份 asm，等待点数翻倍。
- 用 clock64 量时，结束时间戳要放在依赖等待结果的谓词下（`t1 = (v == SENTINEL) ? 0 : clock64()`），否则 `CS2R SR_CLOCKLO` 会被提到等待之前，量出来是 0。

来源：ForgeKernel `hw_kb/cuda/sm100/mbarrier_try_wait_fastpath_layout.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 3 条契约全部 PROBE PASS（六种写法数值正确、每个等待点的 SASS 布局分类、clock64 读数）；布局只在单等待点 kernel 里测过，整核收益未认证。
