<!-- tags: gemm, attention; symptoms: smem-conflict, spill, reg-pressure; sm90: sm_90a; evidence: static; bound: compute; role: method; needs: tensor-core; h20: untested -->
# mma_operand_source_verify：从 SASS 静态确认 WGMMA 的 A 操作数到底来自寄存器（RS）还是共享内存（SS）

**适用** 设计上决定某条 GEMM 链的 A 操作数走 RS（上一条链的累加器片段留在寄存器里直接喂下一条链），需要一条可机读的验收线，而不是只看寄存器数落在预算内。
**SM90** 需 sm_90a：判读对象是 SM90 的 wgmma 指令族（`HGMMA`/`QGMMA`/`IGMMA`/`BGMMA`）。

## 症状
- 寄存器数「达标」（恰好落在 producer/consumer 的混合均值上），但操作数实际仍经 smem 中转：片段先 `STS` 写入共享内存、再由 MMA 的描述符读回。条目记录的失败案例里读写两侧 wavefront 各高约 1.9×。
- 「预算留出来了」≠「路径建成了」。

## 做法
SM90 wgmma 指令族的操作数顺序是 `acc, A, B, ...`，只做一次静态反汇编普查：

- **SS 形式（A 经 smem）**：A 槽是矩阵描述符

```
HGMMA.64x64x16.F32 R80, gdesc[UR4], gdesc[UR6], ...
```

- **RS 形式（A 来自寄存器）**：A 槽是寄存器

```
HGMMA.64x64x16.F32 R80, R8, gdesc[UR6], ...
```

B 槽永远是描述符；cuobjdump 与 NCU source page 两种 dump 里描述符都写作 `desc[...]` / `gdesc[...]`。对主 kernel 的 SASS 统计 A 槽形式，得到 `mma_total` / `a_reg` / `a_desc`（条目的工具 `sass_census.py` 输出行为 `SASS-OPERANDS kernel=<name> mma_total=N a_reg=N a_desc=N a_other=N`；我们用 `cuobjdump -sass` + 正则即可）。

## 判据
- `a_reg ≥ 该 RS 链每 tile 的 HGMMA 拍数`，链上所有拍都必须是 REG-A 形式；不要写成「>0」——一条侥幸的 REG-A 不能替整条链担保。
- 必须与 spill 线成对：主 kernel 无 spill（条目用 NCU 的 `spill_ld_sectors + spill_st_sectors == 0`；我们用 `cuobjdump -res-usage` 的 `STACK` 与 SASS 里 `LDL`/`STL` 条数为 0）。
- 先确认普查的 kernel 名就是耗时主导的那个 kernel。

## 上游数字
没有计时认证。条目只给了失败案例的读数：未建成 RS 时读写两侧 wavefront 各高约 1.9×；「只建了喂入路径、没做寄存器经济」的案例里 spill 从 0 涨到数千万 sector、整个 kernel 变慢（均未给具体时间）。

## 陷阱
1. RS 是用寄存器压力换 smem 流量；「RS 建成 + spill」比不建更糟。普查绿 + spill 红 = 寄存器账不平，应改回走 smem。
2. 阈值按链的拍数定，不是按存在性。
3. 普查行与别的 stdout 共用管道，kernel 名对不上的普查什么也证明不了。

来源：ForgeKernel `hw_kb/cutedsl/sm90/mma_operand_source_verify.md`（Apache-2.0）。条目的认证状态：这是一条读数配方，条目未标注探针认证或 DSL 版本；失败模式为其运行中的观察记录。
