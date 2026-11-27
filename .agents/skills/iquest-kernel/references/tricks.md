<!-- kind: method; trust: h20-measured; scope: 评测机 H20 上实测过的优化技巧清单（访存 M1–M7、固定开销与收尾 O1–O5、计算 C1–C6），每条带平台实测数字和代码位置 -->
# Trick checklist (measured on the contest H20 / its judge, practice contests 2026-11-16 .. 11-27)

> 同步自主仓库 `agent/knowledge/tricks.md`（循环把它拷进工作区当 TRICKS.md）。文中 `problems/...`、`agent/...` 路径指主仓库。更新时改主仓库那份再同步过来。
> 标 EXPERIMENT 的条目依赖 CUDA 不保证的前提，只记录实测效果，不能照抄进正式提交。

Every loop keeps CHECKLIST.md: one line per id below with its status for THIS problem:
`untested` | `gain <case: before -> after>` | `no-gain <case: before -> after>` | `n/a <why it cannot apply>` | `skip <why not worth a round>`.
It is a menu, not a to-do list: mark what cannot apply as n/a in the first round, then try the items in order of expected gain
on the largest gaps of the gap table x how cheap they are (M1 / M4 are one line, M2 / O2 a small function, C3 several rounds).
Numbers are platform times unless marked "probe". Code for each item: the file named under "where".

## Memory traffic (any case whose time is near the read / write floors of the gap table)
- M1 load-hint: loads with `ld.global.L1::no_allocate` or an L2 `evict_first` policy (createpolicy + ld.global.L2::cache_hint).
  The judge's L2 clean leaves dirty lines; a plain load evicts (writes back) one for each line it brings in.
  triplet-margin 78.3 -> 71.5 us total; 50 MB read 24.4 -> 20.9 us (probe). Where: problems/triplet-margin/best.cu `ld4`.
- M2 persist-input: keep the INPUT resident in L2 across the judge's clean (allowed, FAQ 75 / 78): in the untimed warm-up
  call of each case set cudaLimitPersistingL2CacheSize and an access policy window over the input on stream 0 (where the
  judge refreshes the input). Size the carve-out per case: whole input when input + the rest of the working set fit 60 MB
  (threshold 1024x768 4.35 -> 3.84, 1920x1080 6.6 -> 5.6; triplet 128x4096 6.82 -> 5.57); a PARTIAL carve-out
  (hitRatio = carve / bytes) when they do not (threshold 4K: 33 MB carve 21.6 -> 25.9 WORSE, 8 MB carve 21.6 -> 20.57).
  Never change it inside a timed call (+23 us). Max carve-out 37.5 MB, max window 128 MB. Sweep the size with a probe.
  Where: problems/threshold/best.cu `keep_input_resident`, problems/triplet-margin/best.cu `keep_inputs_resident`.
- M3 persist+hint: with M2 in place, evict_first loads help again on the non-persisting part (threshold 4K 20.57 -> 19.4).
- M4 store-hint: L2 evict_last stores for outputs of small / medium cases (threshold 1024x768 4.67 -> 4.3, 1920x1080
  7.82 -> 6.5); on a 33 MB output it did nothing. Where: problems/threshold/best.cu `retain_output`.
- M5 one-shot-blocks: one-shot blocks of 128-256 threads, 2-4 x 16 B in flight per thread per array, not a persistent
  grid-stride loop (copy plateau 3.55 vs 3.28 TB/s). Block shape otherwise barely matters on memory-bound kernels.
- M6 warp-contiguous: one warp load instruction should cover 512 contiguous bytes (32 x 16 B); 32 x 16 B scattered rows was
  +161 % (softmax). Put lanes along the contiguous axis, reduce across rows through shared memory.
- M7 shape-specialise: the shapes are known at launch: pick a kernel / block / split per shape. Most of the gain comes from
  shape-static code (whole row in registers, compile-time trip counts), not from tuning numbers (rms-norm -16 %).

## Fixed cost and finishing (small cases; any case whose time is within a few us of the `empty` floor)
- O1 one-launch: one kernel per call where possible; a second launch costs ~1.5 us, a blocking D2H ~11 us, an allocation
  inside the call synchronises. Keep workspaces static (allocated on the first call, untimed warm-up).
- O2 ticket-finish: reducing to one scalar without a "last block". The FIRST block of the call to arrive (atomicMax of the
  call's generation number, passed from a host-side call counter, on a claim word: it returns a smaller value exactly once
  per call) zeroes the output and publishes the generation with st.release.gpu; every block, after its work, spins on
  ld.acquire.gpu for that number and red.global.adds its share. A block only waits for the claim winner, which has already
  started executing and never waits before publishing (the forward-progress argument of decoupled look-back in single-pass
  scans), so it depends neither on dispatch order nor on co-residency. Platform: triplet 128x4096 5.54 -> 4.83-4.96,
  1024x1024 6.43 -> 5.6-5.9, 256x8192 12.77 -> 11.9-12.1 us; same speed as the unsafe "block 0 zeroes" form, a cooperative
  launch of that form was 0.2-0.4 us slower, a separate zeroing kernel + PDL 2-2.5 us slower (probe triplet_safe_spin.cu).
  Do NOT use the "block 0 zeroes, the others wait for block 0" form: an ordinary launch does not guarantee block 0 runs
  before the waiting blocks fill the GPU. Never rely on the judge's 1.0 pre-fill (the correctness pass zero-fills outputs).
  Where: problems/triplet-margin/best.cu `flag_start` / `flag_add`.
- O3 pdl-second-kernel: when a nonlinear step needs complete partial results from many blocks (hinge of a split row), store
  the partials and launch the finishing kernel with programmatic dependent launch (cudaLaunchKernelEx +
  programmaticStreamSerialization; griddepcontrol.launch_dependents in the first, .wait in the second). Every in-kernel
  "last block" variant (fence or acq_rel counter) was 2-3 us slower. triplet 256x16384 22.0 -> 19.1 us.
- O4 barrier-blocks: kernels with block-wide barriers: 128-thread blocks sit on the copy ceiling, 512 threads cost 11-48 %.
- O5 grid-sync: a grid-wide barrier inside one launch needs guaranteed co-residency: use a cooperative launch
  (cudaLaunchCooperativeKernel / cooperative_groups grid sync) with the grid checked against the measured occupancy.
  A spin barrier in an ordinary launch is NOT safe even when the register / shared-memory count says the grid fits, and a
  timeout that exits the spin leaves a partial (wrong) result. Practice-contest record: edge-detect and frobenius-norm used
  ordinary launches with a spin barrier and a timeout (one WRONG_ANSWER came from exceeding the resident capacity); the
  alternatives are two kernels (+~1.5 us, PDL hides part) or a cooperative launch.

## Compute (cases far above the memory floors)
- C1 precision-space: before building, list every precision scheme with its cost and its SIMULATED error against the
  checker's tolerance (numpy). fp16 hi/lo split with three products is fp32-accurate (error 1.7 % of tolerance);
  fp16 main product + two int8 fixed-point corrections is 6-16 % of tolerance; a single fp16 product fails (WRONG_ANSWER).
  Anything less accurate than fp32 is labelled REDUCED PRECISION and needs the user's decision.
- C2 two-tensor-paths: WGMMA and legacy mma.sync have separate budgets: WGMMA 71.2e12 fp16 MAC/s plus mma.sync 23e12 at a
  3:1 split (int8: 142 + 92). upper-trig-matmul 6.88 -> 6.59 ms.
- C3 prepass-images: quantise / split the operands ONCE in a pre-pass kernel into ready-made shared-memory images, fetch them
  with cp.async.bulk (TMA, 32 KB per copy) + mbarrier, issue the fetch before the WGMMA. 16 B cp.async / LDG+STS staging
  ran at ~20 GB/s per SM. upper-trig-matmul (reduced precision) 4.9 -> 4.2 ms.
- C4 regs-per-block: a 256-thread block gets 254 registers per thread, a 288-thread block only 168 (three warpgroups
  budgeted). Spills cost more than an extra producer warp saves.
- C5 slab-accumulate: Tensor Core accumulation truncates toward zero: accumulate each K slab from zero (scale-d = 0) and add
  it to an fp32 master with ordinary adds (n = 8192 error 4e-3 -> 6e-5).
- C6 smem-strides: staging writes with SBO / LBO multiples of 128 B give 8-16-way bank conflicts; strides of 16 / 32 mod 128
  bring it to 2-way (staging 3.7x faster).
