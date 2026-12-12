# One V100 PCIe on a CPU without AVX2: the v0.12 retest

Measured in December 2026 on the machine of the [v0.7 report](one-v100-avx-only-xeon.md), with a clean build of
v0.12.0-v100.1 at `sm_70`. The AVX1 expert rows have been in the engine since v0.8; this retest runs them through the
CPU test suite, starts the engine from cold, and benches the same 87.6 GB pack.

## The machine

| | |
|---|---|
| GPU | 1 x Tesla V100-PCIE-32GB |
| Power limit | 250 W, the card's VBIOS default, never raised |
| CPU | 2 x Intel Xeon E5-2660 v2 (Ivy Bridge-EP, 20 physical cores), AVX and F16C, **no AVX2 and no FMA** |
| Memory | 112 GB in 7 x 16 GB DIMMs, **uneven across the sockets**: socket 0 (NUMA node 0) has 3 of its 4 channels filled (48 GB), socket 1 has all 4 (64 GB) |
| Memory topology | 107.8 GiB usable: 46.9 GiB local to node 0, 61.0 GiB to node 1; node distance 10 local, 21 across |
| System | Linux, CUDA 12.9 (driver 580.178.04), gcc 14.3, CMake 4.2.3, the engine built for `sm_70` |
| Version | v0.12.0-v100.1 (`c9618b44`) |
| Pack | `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB, the file from the v0.7 run, unchanged since 25 November), int8 KV cache, 66,661-token context |

## What v0.12 changes here

The v0.7 report was written on the branch that added these rows. They are in the engine since v0.8: a CPU with AVX and
no AVX2 starts the expert tier itself, with no branch and no local patch.

The i-quant rows are the v0.7 code. Two things moved around them: upstream's #789 made the quantizers write a block
with a NaN as `d = NaN` with zero codes and sums, which the AVX1 Q8_K quantizer follows, and the router dot now takes
the tokens in chunks of eight with the tail handled (its parity below). Nothing in the rows changed the arithmetic the
v0.7 report measured.

The one gap the CPU suite found is not in the expert path: it is the CPU image encoder, below.

## Build

The README's seven model families, at `sm_70`, with the tests:

```sh
cmake -S . -B build70-v012 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4" \
  -DBUILD_TESTING=ON
cmake --build build70-v012
```

A clean build, Ninja across the machine's 40 threads: 1,194 targets in 57 minutes, no errors. It produced the engine,
the seven model families, and the CPU tests below.

## The CPU tests

`build70-v012/iq_avx1_test` passes all eight gate/up and down pairs: the worst aggregate error against the
double-precision reference is 1.86e-7 (IQ3_XXS/Q2_0's gate/up rows), and a token's rows are identical alone, in a
window of 2 to 8, and over any row range. The AVX1 Q8_K quantizer is byte-for-byte ggml's reference on all 64 cases
(16 patterns at widths 256, 512, 2560 and 6144), and the engine's `native_quant_act` and `native_quant_h` are
byte-identical too.

`build70-v012/router_dot_parity` reports 0 failures: 3.25e-7 against the double reference at one token, 3.24e-7 at
eight, and 1.043 ms for one layer's router at four tokens.

`ctest -L cpu` on the build: **131 passed, 8 failed, 6 skipped of 145**. The seven failures are the formats the AVX1
table does not carry: the parity tests for Q2_K, Q3_K and Q6_K, IQ1_S and MXFP4, plus `expert_layout_test` and
`file_expert_source_test`, whose fixtures use those formats and the other unsupported ones. A pack of those formats has
no CPU expert rows on this CPU, and is refused at startup, as the v0.7 report said. The eighth failure is
`vision_gemm_cpu_test`.

`tools/check_isa_isolation.py` on the same build reports 0 AVX-512 functions outside the dispatched kernels, so no
AVX-512 instruction leaked into the AVX1 rows.

## The vision test

`vision_gemm_cpu_test` dies on an illegal instruction (SIGILL, exit 132) on this CPU. `src/vision/gemm_cpu.cpp` and
the test are compiled for AVX2 with FMA and F16C and check nothing at run time. The benchmark runs never take that
path: `--vision dynamic`, the default, reads images on the card, and no image was sent to these engines.

Upstream fixed it in v0.13 (`c279c59`): `--vision cpu` now refuses on a CPU without AVX2, FMA and F16C and prints the
reason, and `vision_gemm_cpu_test` returns 77, a skip for ctest. The v0.12 build measured here predates that fix.

## The engine

A cold start with `--gpu 0 --max-context 66661 --kv int8` logs `AVX-1 (no AVX2)` and refuses nothing. The expert
cache holds 13,149 slots (24.97 GiB of VRAM), the pool runs 19 workers plus the host thread, and 46.8 GiB of experts
sit in VRAM (25.0 GiB) and RAM (21.9 GiB), with none read from the file.

The four layer pairs the pack uses - IQ3_XXS/IQ4_NL, IQ2_S/IQ4_NL, IQ2_S/Q2_0 and IQ4_XS/IQ4_NL - all run their rows
on the AVX1 table, and a one-token generation ran to completion.

## Speed

`basalt-bench --community` on this machine, one V100 PCIe at its 250 W default, each measurement a cold engine start,
int8 KV cache, 66,661-token context:

| | v0.7 (`9108d186`) | v0.12 (`c9618b44`) |
|---|---:|---:|
| Prefill, 16K prompt | 1,107.0 | **1,049.5** |
| Prefill, 64K prompt | 1,109.7 | **1,081.1** |
| Decode, summed over the three fixtures | 135.7 | **132.6** |
| Decode, conversation / structured / prose | 97.5 / 159.4 / 83.6 | 90.8 / 158.7 / 81.4 |
| Draft acceptance, conversation / structured / prose | 70.7% / 94.1% / 65.4% | 65.2% / 96.6% / 61.3% |
| RAM read, GB/s | 81.3 | 81.2 |

The row is the second of two v0.12 runs. The first read 131.7 tokens/s and 1,047.9 / 1,084.7 tokens/s of prompt,
0.7% away on decode and 0.2% / 0.3% on the prompts, so the numbers are stable inside one session. Against the v0.7
row, decode is 2.3% lower, the 16K prompt 5.2% lower and the 64K prompt 2.6% lower.

The expert rows are the v0.7 code and the RAM probe is level (81.3 against 81.2 GB/s), so neither a different row nor
a slower memory explains it. Decode follows the draft counts, which are lower on conversation and prose; the prompts,
which use no drafts, are 2.6% to 5.2% lower, and the engine changed in many ways between the two releases. This is one
machine, three weeks apart, with no v0.7 build beside v0.12 to make an A/B of it; the honest reading is that v0.12 is
a few percent under the November row on the same pack.

The row is [a8158e08c9ca.json](runs/qwen3.8-flash-next/a8158e08c9ca.json), with the hardware the bench measured before
the engine started: 20 cores, RAM read 81.2 GB/s, PCIe 3.0 x16, 11.5 GB/s host-to-device.

## What it shows

- **A CPU without AVX2 runs the tier from the engine itself.** The card's expert cache holds part of the pack and the
  expert pool computes the rest out of system RAM on the AVX1 rows; the engine starts on this CPU with no build flag
  and no patch.
- **The rows are exact and stable.** They match a double-precision reference to 1.9e-7 in the worst case, a token's
  rows do not depend on the window width or on its position in it, and the activation quantizer is byte-identical to
  ggml's, which is what keeps the CPU tier's answers the same as llama.cpp's for the same tensor.
- **v0.12 is within a few percent of the v0.7 report.** On the same pack, with the same rows and the same memory
  speed, the decode rate is 2.3% lower and the prompts 2.6% to 5.2% lower than the November row; the two v0.12 runs
  agree within 0.7%.

## Limits

- **Only the i-quant packs.** The AVX1 table covers the gate/up rows of IQ3_XXS, IQ3_S, IQ2_S and IQ4_XS and the down
  rows of IQ4_NL and Q2_0, which is what the Flash-Next i-quant packs use. A pack of another format (IQ1_S, IQ1_M,
  IQ2_XXS, IQ2_XS, the K-quants, NVFP4 or MXFP8) is refused at startup, by name, on such a CPU. Q4_K was not tested:
  there is no Q4_K pack of the Flash-Next on this machine, and the AVX1 table has no K-quant rows.
- **One machine, one pack.** One card, one 87.6 GB pack, one power limit, and memory that is uneven across the two
  sockets (48 GB over three channels on one, 64 GB over four on the other) with the pool's workers unpinned, so the
  tier's share of these numbers is a mixed local and cross-node one. Nothing here isolates how much of the decode rate
  the CPU pool carries against the card's expert cache; both did work in every window.
- **The label in the row.** The row records the label the tool prints, `IQ2_S`; the pack it ran is
  `Qwen3.8-FN-UD-IQ3_XXS.basalt`.
- **The vision path.** The CPU image encoder is not part of these runs: the default `--vision dynamic` reads images on
  the card, and v0.13 is the first release where `--vision cpu` refuses on this CPU instead of stopping at the first
  picture.

Back to the [README](../../README.md).
