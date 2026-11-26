<!-- tags: elementwise, attention, gather-select, any; symptoms: slow-math; sm90: yes; evidence: mixed; bound: compute; role: technique; needs: none; h20: untested -->
# branch_free_select_mask：逐列有效位用 select 写，不要把位转成 float 再乘加

**适用** 每列一个 0/1 标志（mask / padding）决定取数据值还是「停泊值」的逐元素路径，例如带 mask 的 softmax 前处理。
**SM90** 可用：只用到 C++ 三目运算符和 `setp` / `selp`，不依赖 Blackwell 特性；但条目的 SASS 直方图和计时是在 sm_100 上读的，sm_90 上要重新读一遍 SASS。

## 症状
- SASS 里每列一条 `I2F*`（`I2FP.F32.U32`），后面跟 `FMUL` / `FFMA`；源码里有 `(float)bit` 或等价转换。
- 这段代码受 FMA 管线 / 发射限制（`FFMA` / `FMUL` / `FADD` 占多数）。

## 做法
```cpp
// b: this column's flag (0 / 1), park: the parked value.
y = b ? x : park;                       // C++ ternary -> ISETP + FSEL, no branch

// Equivalent inline PTX (same SASS histogram as the ternary; no need to hand-write it):
asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\tselp.f32 %0, %2, %3, p;\n\t}"
    : "=f"(y) : "r"(b), "f"(x), "f"(park));

// Anti-pattern:
const float f = (float)b;               // I2FP.F32.U32
y = fmaf(x, f, (1.f - f) * park);       // FADD + FMUL + FFMA
```
默认写三目运算符即可，不需要手写 asm。

## 判据
`cuobjdump -sass`：每 16 列应有 `FSEL=16`、`I2F*=0`、`BSSY=0`。看 `FSEL` 的条数和 FMA 管线指令数，不要只看 `I2F`：编译器若看出标志只取 0/1，转换指令的形态可能变，但多出来的乘加不会消失。

## 上游数字
B200（sm_100），每 SM 2 个 CTA × 256 线程，两轮交错计时相差 <3%：
- 指令数：16 列时 float 写法多 16 条 `I2FP` 和 48 条 FMUL+FFMA+FADD，总计 182 条对 151 条。
- t(float)/t(select)：下游是 FFMA 链（FMA 管线受限）= 1.203（每 SMSP 只有 1 个 warp 时仍为 1.182）；下游是行 max + `FMNMX` 截断（ALU 管线受限）= 0.965（float 写法不慢，略快）；下游是 `ex2`（MUFU 受限）= 1.011。
- 管线归因是对这些读数的解释，条目没有用 NCU 分管线计数器单独认证。

## 陷阱
1. 快慢取决于哪条管线是瓶颈：select 的 `ISETP` / `FSEL` 走 ALU 管线，float 写法把工作挪到 FMA 管线。只有 SASS 显示 ALU 管线是瓶颈时才考虑别的写法，并且要在同一次作业里实测。
2. 停泊值用有限的大负数（如 `-1e30f`），不要用 `-inf`：后面若有 `x - max`，`(-inf) - (-inf) = NaN`。
3. 条目的探针用 `__byte_perm` 从打包字里取标志字节，编译器只看到「某个字节」；自己的代码里编译器掌握的信息不同，SASS 形态要自己读。

来源：ForgeKernel `hw_kb/cuda/sm100/branch_free_select_mask.md`（Apache-2.0）。条目的认证状态：B200 上 CUDA 模式 GPU 认证（6 项契约全部 PROBE PASS，探针未随发布附带）；SASS 形态对三种下游都已认证，计时只在 FMA 管线受限的下游上是收益。
