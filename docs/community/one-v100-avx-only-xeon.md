# One V100 PCIe on a CPU without AVX2: the AVX1 expert tier

Reported by **igorxp5** in November 2026, on the machine that runs this fork's development server. It is the first run
of Lapilli on a **CPU with no AVX2**, and the reason this branch exists: before its AVX1 kernels the engine refused to
start on this CPU, whatever the card. A retest on v0.12, with these rows in the engine, is in
[one-v100-avx-only-v0.12.md](one-v100-avx-only-v0.12.md).

## The machine

| | |
|---|---|
| GPU | 1 x Tesla V100-PCIE-32GB |
| Power limit | 250 W, the card's VBIOS default, never raised |
| CPU | 2 x Intel Xeon E5-2660 v2 (Ivy Bridge-EP, 20 physical cores), AVX and F16C, **no AVX2 and no FMA** |
| Memory | 112 GB in 7 x 16 GB DIMMs, **uneven across the sockets**: socket 0 (NUMA node 0) has 3 of its 4 channels filled (48 GB), socket 1 has all 4 (64 GB) |
| Memory topology | 107.8 GiB usable: 46.9 GiB local to node 0, 61.0 GiB to node 1; node distance 10 local, 21 across |
| System | Linux, CUDA 12.9, the engine built for `sm_70` |
| Pack | `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB), int8 KV cache |
| Build | commit `9108d18671` of `feat/avx1-cpu-kernels` |

## Why a CPU without AVX2 was the blocker

The card is 32 GiB and the pack is 87.6 GB, so the expert tier is split: the GPU's expert cache holds what fits and the
CPU pool computes the rest out of system RAM. Every layer of this pack is one of the i-quant pairs the AVX1 tier covers:

```
IQ2_S/IQ4_NL   IQ2_S/Q2_0   IQ3_XXS/IQ4_NL   IQ4_XS/IQ4_NL
```

Before this change the engine refused such a CPU at second zero, whatever the pack:

> basalt generate: error: this CPU (Intel(R) Xeon(R) CPU E5-2660 v2 @ 2.20GHz) does not support AVX2 with FMA and
> F16C, which this engine's CPU expert kernels need

and the extracted ggml table had no AVX1 entry either, so `native_fmt` would have refused the pack's layers a moment
later: the CPU tier was AVX2 at the least, top to bottom.

## The change

Three pieces, ported from Strata's AVX1 tier (see the commit `kernels: AVX1 expert rows so CPUs without AVX2 run the
CPU tier`):

- **`iq_avx1.cpp`**: 128-bit (SSSE3/SSE2, no FMA) multi-token rows for the gate/up i-quants IQ3_XXS, IQ3_S, IQ2_S and
  IQ4_XS and the down formats IQ4_NL and Q2_0, plus an AVX1 Q8_K activation quantizer. Each 32-value chunk is decoded
  once per verify window and every token applies it with a load, a sign, `pshufb`, `maddubs`, `madd` and an add; the
  float accumulation is 128-bit SSE2, there being no FMA.
- **`ggml_cpu_dots_avx1.cpp`**: an AVX1 `ggml_type_traits_cpu` table, so `ggml_get_type_traits_cpu` answers on such a
  CPU instead of returning `nullptr`. The dispatch picks AVX-512, then AVX2, then AVX1.
- **The wiring**: `native_expert` gains an AVX1 rung for the gate/up and down rows and for the Q8_K quantizer, and the
  startup check now asks for AVX instead of AVX2.

`iq_avx1.cpp` is compiled for `-msse4.2 -mavx -mno-avx2 -mno-fma -mno-f16c`, so no new instruction can leak into the
older path, and it is only ever called behind the run-time AVX check.

## Parity

`build/iq_avx1_test` (new, `ctest -L cpu`) checks the rows against a plain double-precision reference (the weights and
the activation dequantized, the products summed in double) at the model's geometry, 1 to 8 tokens, on random weights,
on weights pinned to their extreme codes and to zero, and with saturating activations. The error below is the
aggregate `sum|diff| / sum|ref|`; a token's rows are also required to be bit-identical to that same token's
single-token call, and row ranges of any length to give the bits of the full range:

| Gate/up, down | gate/up rows | dot rows | down rows | token count / row range |
|---|---:|---:|---:|---|
| IQ3_XXS / IQ4_NL | 8.3e-08 | 7.0e-08 | 1.0e-07 | identical |
| IQ3_S / IQ4_NL | 7.4e-08 | 7.3e-08 | 7.6e-08 | identical |
| IQ2_S / IQ4_NL | 1.1e-07 | 7.2e-08 | 8.6e-08 | identical |
| IQ4_XS / IQ4_NL | 4.9e-09 | 3.7e-08 | 7.9e-08 | identical |
| IQ3_XXS / Q2_0 | 1.9e-07 | 1.1e-07 | 8.1e-08 | identical |
| IQ3_S / Q2_0 | 1.3e-07 | 7.4e-08 | 8.9e-08 | identical |
| IQ2_S / Q2_0 | 8.3e-08 | 7.9e-08 | 8.8e-08 | identical |
| IQ4_XS / Q2_0 | 4.9e-08 | 3.6e-08 | 9.4e-08 | identical |

`q8k_quant_avx1` is byte-for-byte ggml's `quantize_row_q8_K_ref` on all 64 combinations of 16 activation patterns
(random, scaled by 1e-3 and 1e4, uniform, all-zero, alternating zero blocks, one value per block, the largest
magnitude twice, extremes beside ordinary values, denormals, the grid and its ties, NaN and infinity) and the four
widths 256, 512, 2560 and 6144; the engine's own `native_quant_act` and `native_quant_h` are checked the same way.

## Speed, the kernel

`build/iq_avx1_test --bench` on this CPU (one thread, 128 MB of expert blobs, so the weights stream from DRAM as in
decode). It compares the multi-token kernel with the AVX1 table's per-token `vec_dot` for the same rows, which is what
a layer takes without the multi-token rung:

| Gate/up, down | nt | per-token, ms/expert | AVX1 multi-token, ms/expert | |
|---|---:|---:|---:|---:|
| IQ3_XXS / IQ4_NL | 4 | 6.035 | **2.535** | 2.38x |
| IQ3_S / IQ4_NL | 4 | 5.044 | **2.707** | 1.86x |
| IQ2_S / IQ4_NL | 4 | 4.511 | **2.558** | 1.76x |
| IQ4_XS / IQ4_NL | 4 | 3.614 | **2.368** | 1.53x |
| IQ3_XXS / Q2_0 | 4 | 4.435 | **2.491** | 1.78x |
| IQ3_S / Q2_0 | 4 | 4.934 | **2.739** | 1.80x |
| IQ2_S / Q2_0 | 4 | 4.360 | **2.599** | 1.68x |
| IQ4_XS / Q2_0 | 4 | 3.551 | **2.389** | 1.49x |

At one token the two are the same work and the kernel is 1.10x to 1.17x ahead of the per-token call; the gain is at two
to four tokens, where the weights are decoded once for the window instead of once per token. The per-token path streams
its blob `nt` times (1.4 to 3.0 GB/s) and the multi-token kernel reads it once, so at four tokens the second path does
the same arithmetic for 1.5x to 2.4x less time. The kernel's own rate (0.6 to 3.4 GB/s against the bytes it reads) is
well under this box's DRAM bandwidth, which puts the limit in the 128-bit decode, not in the memory: 128-bit lanes have
no AVX2 `vpgather` or `vpdpbusd` to lean on.

## Speed, the engine

`basalt-bench --community` on this machine, one V100 PCIe at its 250 W default, each measurement a cold engine start
(29 s to ready, 51.7 GiB of experts loaded, int8 KV cache, 66,617-token context):

| | |
|---|---:|
| Prefill, 16K prompt | 1,107 tokens/s |
| Prefill, 64K prompt | 1,110 tokens/s |
| Decode, summed over the three fixtures | **135.7 tokens/s** |
| Decode, conversation / structured / prose | 97.5 / 159.4 / 83.6 tokens/s |
| Draft acceptance, conversation / structured / prose | 70.7% / 94.1% / 65.4% |

The row is in [its run file](runs/qwen3.8-flash-next/187573a98421.json), with the hardware the bench measured before
the engine started: 20 cores, RAM read 81.3 GB/s, PCIe 3.0 x16, 11.2 GB/s host-to-device.

The memory side of that is lopsided, and it sits on the path this tier uses. The 112 GB are not spread evenly over the
two sockets: node 0 has three of its four channels filled (48 GB) and node 1 all four (64 GB), so one node reads with
three quarters of the other's channel count, and a read that crosses the boundary costs 21 against 10 locally. The
pool's workers are not pinned to a socket, so which expert blobs are read locally and which cross the boundary is the
scheduler's call, window by window. The 81.3 GB/s figure the bench records is the same kind of aggregate: one thread
per physical core, all 20 streaming a 2 GiB buffer at once, both nodes in play.

For scale, the other single-V100 report on this fork (a 32 GB PCIe card with an i9-10940X, an `IQ3_S` pack) reads
about 100 tokens/s at a 128K context; this one reads 135.7 with a CPU that is slower on every axis. The difference is
the pack and the prompt depths, not the CPU, and the two are not measured the same way.

## What it shows

- **A CPU without AVX2 no longer stops the engine.** On this machine the CPU tier is not a corner: the card's expert
  cache holds 24.97 GiB of the pack's experts (13,149 slots at a 66K context) and the rest is computed out of system
  RAM by 19 expert-pool workers and the host thread.
- **The AVX1 rows are exact and stable.** They match a double-precision reference to 2e-7 in the worst case, a token's
  rows do not depend on the window width or on its position in it, and the activation quantizer is byte-identical to
  ggml's, which is what keeps the CPU tier's answers the same as llama.cpp's for the same tensor.
- **The multi-token rung is what makes the tier usable.** At four tokens it does the same work in 1.5x to 2.4x less
  time than the per-token dots it replaces, by reading and decoding each weight row once per window.

## Limits

- **Only the i-quant packs.** The AVX1 table covers the gate/up rows of IQ3_XXS, IQ3_S, IQ2_S and IQ4_XS and the down
  rows of IQ4_NL and Q2_0, which is what the Flash-Next i-quant packs use. A pack of another format (IQ1_S, IQ1_M,
  IQ2_XXS, IQ2_XS, the K-quants, NVFP4 or MXFP8) is refused at startup, by name, on such a CPU. That is a narrower set
  of packs than a CPU with AVX2 takes, and no attempt is made here to add scalar dots for the rest.
- **No A/B.** There is no "before" to compare with: the engine refused to start on this CPU, so no throughput existed.
  The comparable pair is inside the microbench above (the same AVX1 table, with and without the multi-token rung).
- **One machine, one pack.** One card, one 87.6 GB pack, one power limit, and memory that is uneven across the two
  sockets (48 GB over three channels on one, 64 GB over four on the other) with the pool's workers unpinned, so the
  tier's share of these numbers is a mixed local and cross-node one. Nothing here isolates how much of the decode rate
  the CPU pool carries against the card's expert cache; both did work in every window.

Back to the [README](../../README.md).
