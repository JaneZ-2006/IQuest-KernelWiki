<!-- tags: any; symptoms: none; sm90: yes; evidence: static; bound: any; role: method; needs: none; h20: untested -->
# ptx_sass_census_criteria：用 PTX/SASS 指令计数验证「机制确实落到指令里」时，别把计数工具的错当成 kernel 的错

**适用** 任何「数值上看不出来、只能靠指令足迹确认」的机制：异步拷贝、barrier、packed 转换、`LDSM`、`setmaxnreg`。这是一条**读数方法**，不教机制本身。
**SM90** 可用：只涉及 PTX/SASS 文本的拼写与计数方式，条目来自 sm90 树。

## 症状
- 某个指令计数判据单独 FAIL（计数为 0），而同一轮的数值正确性判据 PASS。数值判据走的正是被怀疑的路径 ⇒ 路径是通的 ⇒ **先怀疑计数方式，不要改 kernel**。
- `count == 0` 既可能是「机制缺失」，也可能是「数错了」，在 `assert count >= N` 里两者完全一样。

## 做法
1. **先打直方图再下结论**：把该族所有出现的 opcode 及次数无条件打印出来，意外的拼写就变成可见的，而不是悄悄计 0。
2. **按「族 + 限定词」分类，不按字面助记符**。条目记录的两次拼写漂移：
   - barrier：判据写成 `bar|barrier` 后跟 `.sync`/`.arrive`，而当前 NVPTX 发出的是 ISA 8.x 的 `barrier.cta.{sync,arrive}.aligned`；
   - packed 转换：判据写死 `cvt.rn.bf16x2.f32`，实际发出的是 `cvt.rn.satfinite.bf16x2.f32`。
3. **目标形式和失败形式分开计数，绝不合并**（例如 packed `bf16x2` 与逐元素标量 `cvt…bf16.f32`）。
4. PTX 操作数可能是寄存器而不是立即数（条目原始行：`bar.sync %r780, %r781;`）；要归属 id 需按**单个文件**建 `mov.u32 %r, imm` 表，跨文件合并会串线，同名冲突就放弃归属。
5. SASS 侧交叉核对（不共享 PTX 的拼写假设），条目的正则：

```python
_FAMILY = re.compile(r"\bcvt\.[A-Za-z0-9_.]+")
# 前导 \b 恰好排除 mbarrier
OPC_ANY = re.compile(r"\b(?:barrier|bar)((?:\.[A-Za-z0-9_:]+)*)")
re.findall(r"\bBAR\.(SYNC|ARV|RED)[A-Z_.0-9]*\s+([^;,\n]+)", sass)
```

6. 计数为 0 时的取证兜底：把那个 helper **单独编译**（只编译不运行），看它在干净环境下到底发出什么。

## 判据
- 判据旁必须同时有事实行（直方图或原始匹配行）。条目的成品形式：`cvt opcodes: cvt.rn.satfinite.bf16x2.f32=96 cvt.s16.s8=10 ...`，足迹行 `cvt_pack=96 cvt_scalar=0`。
- 强判据（操作数归属到目标 id）可能两侧都达不到；可退到弱判据（只数 opcode），但要写明这轮是谁承担了结论，且弱判据必须仍能拒绝它本该拒绝的反例。

## 上游数字
没有计时认证（读数方法）。条目记录的一次判定日志：`ptx-ids=False sass-ids=False mechanism=True (opcode tally blocking=9 one-way=3)`，即强判据不可达、弱判据承担结论。

## 陷阱
- `\b(?:barrier|bar)` 不匹配 `mbarrier`：数 CTA barrier 时正好，数 mbarrier 时永远是 0。
- 内联 asm 的 dump 里语句可能没有 `;` 结尾；操作数解析要「到 `;` 或行尾」，否则整张表清零。
- 按循环区域统计的量依赖回边：全展开的 kernel 上 `DEPBAR` / `LDGDEPBAR` 不属于任何区域，读成空只表示没人数；改动引入回边后它们会「凭空出现」，不是机制变化。
- 条目中关于 `rings` / `cache_ops` / `mbar_*` 等轴的大段读法是 ForgeKernel 自己的 dossier 工具的输出，对没有该工具的流程不适用；唯一可迁移的结论是：寄存器分配或同步重排会让派生统计量变化，只有拷贝指令本身的种类/计数（如 `UTMALDG` / `UTMASTG`）变了才算机制变了，而它不变也不能排除同步/调度结构变了。

来源：ForgeKernel `hw_kb/cutedsl/sm90/ptx_sass_census_criteria.md`（Apache-2.0）。条目的认证状态：barrier 与转换两处拼写漂移各有一个 GPU probe PASS 记录（探针未随发布）；其余读数条目为 KEEP 评测的前后读数，无 `max_diff` 探针，末条标注「KEEP-certified」。条目未注明 DSL 版本。
