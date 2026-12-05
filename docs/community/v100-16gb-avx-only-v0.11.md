# V100 16 GB on a CPU without AVX2: the v0.11 retest and NVLink P2P

Measured on four Tesla V100-SXM2 16 GB cards with a native `sm_70` build, using the fork's 16 GB layout for
Qwen3.8-Flash-Next `UD-IQ3_XXS`. The CPU has AVX and F16C but no AVX2, no FMA and no AVX-512, so an expert left in RAM
runs on the AVX1 expert tier.

## The machine

| | |
|---|---|
| GPUs | 4 x Tesla V100-SXM2 16 GB, compute capability 7.0 |
| Topology | NVLink pair 0-1 and 2-3; `nvidia-smi topo -p2p r` reports `OK` for every ordered pair |
| IOMMU | `intel_iommu=on iommu=pt` |
| CPU | Intel Xeon E5-2697 v2 (AVX, F16C; no AVX2, no FMA, no AVX-512) |
| RAM | 121 GiB |
| Software | CUDA 12.9, gcc-14, CMake 4.2.3, Linux 7.0.0 |
| Power limit | 300 W per card |
| Version | v0.11.0-v100.1 plus the fork's 16 GB commits (`1d75e1eb`), `sm_70` |
| Pack | `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB, 51.7 GiB loaded) |

## Build

```sh
CC=gcc-14 CXX=g++-14 cmake -S . -B build70 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14
cmake --build build70 -j24
```

On v0.11 the 15 `mmq` instance translation units invalidated by the new `mmq.cuh` took about 55 minutes each in
`ptxas` at `sm_70` on this 24-thread Xeon; the same units took seconds before the rebase. A targeted engine, bench and
tests build took about two hours. The runtime numbers below are from that build; the build time is a finding, not a
recommendation.

## Test A: one 16 GB card

Each cell is one cold run at 300 W from `basalt-bench`, everything else the engine default. The runs used GPU 2, which
was idle; GPU 0 carried a 308 MiB allocation from another process.

All four ran `basalt-bench --model Qwen3.8-FN-UD-IQ3_XXS.basalt --gpu 2 --depth-decode 32` at `-p 8192` (A1, A3) or
`-p 32768` (A2 and its no-resident repeat), with the flags in the table.

| Run | Command | Prompt reading | Writing, 32 tokens |
|---|---|---:|---:|
| A1 | defaults, 8K | 791 t/s | 20.4 t/s |
| A2 | 32K, `--kv int8 --kv-resident 32768 --ram-reserve-mib 10240` | 1,130 t/s | 23.2 t/s |
| A2, no resident | 32K, `--kv int8 --ram-reserve-mib 10240` | 1,155 t/s | 20.3 t/s |
| A3 | 8K, `--vram-reserve-mib 256` | 818 t/s | 24.4 t/s |

No run printed `mmq: out of memory` or `prefill gemm: cublasGemmEx f16: cuBLAS status 13`. A3 logged
`--vram-reserve-mib 256 leaves too little for a prompt read: 512 MiB stay free` and completed. At 32K,
`--kv-resident 32768` is not required on this build; at the original community command's 262144 context it is: the
resident KV line showed 1.0 GiB in VRAM (32 KiB a cell) and the weights take 13.2 GiB, so the whole 8 GiB KV does not
fit.

## The community serving command

The original single-card command, run on GPU 2 (the issue's `--gpu 0`; GPU 0 carried the 308 MiB allocation), was:

```sh
bin/basalt serve Qwen3.8-FN-UD-IQ3_XXS.basalt --gpu 2 --kv int8 --kv-resident 32768 \
  --max-context 262144 --mmap-experts --resident-experts --ram-reserve-mib 10240 \
  --vram-reserve-mib 700 --port 8080
```

It started in 152.9 s with:

```
expert cache 2974 slots, 5.69 GiB of VRAM
RAM 61.59 GiB free, guard 10.00 GiB
placed ram 38.5 GiB ... cuda2 13.2 GiB
kv 1.0 GiB cuda2 solo=262144
```

A 1,899-token request read at 685.5 t/s and wrote 32 tokens at 27.9 t/s (29 of 34 drafts accepted). It logged
`warning: image encoder: refused: the in-engine image encoder needs one GPU's expert cache with a prompt lend region`:
on a 16 GB card the prompt path allocates its own buffers instead of borrowing cache slots, so an image has nothing to
lend.

## P2P

`build/peer_copy_test` printed `peer_copy_test: every ordered pair is byte-exact`. The engine start reported
`peer access: 12 of 12 ordered pairs enabled, 12 kept by the copy self-test` on four cards, 6 of 6 on three and 2 of 2
on two, and `peer access: every Volta pair copied byte-exactly` each time. The IOMMU is `intel_iommu=on iommu=pt`.

## The 2- and 3-card tiers

Each cell is one cold 8K run at 300 W; `--gpu-mode peer` is required with more than one card.

The multi-card runs were `basalt-bench --model Qwen3.8-FN-UD-IQ3_XXS.basalt --gpu 2,3 -p 8192 --depth-decode 32
--gpu-mode peer` (two cards), and the same command with `--gpu 1,2,3` and `--gpu 0,1,2,3`.

| Cards (nvidia-smi) | Prefill | Writing, 32 | VRAM / peer / RAM |
|---|---:|---:|---|
| 1 (GPU 2) | 791 t/s | 20.4 t/s | 13.2 GiB GPU, 38.5 GiB RAM (serve) |
| 2 (GPU 2,3) | 833 t/s | 39.0 t/s | 9.5 / 14.6 / 22.7 GiB |
| 3 (GPU 1,2,3) | 882 t/s | 57.2 t/s | 9.5 / 29.4 / 7.9 GiB |
| 4 (GPU 0,1,2,3) | 307 t/s | 31.1 t/s | 9.2 / 37.6 / 0.0 GiB |

The four-card prefill is the outlier: 307 t/s against 833 to 882 on two and three cards, while an earlier build on the
same four cards read 270 t/s. The two- and three-card runs leave 22.7 and 7.9 GiB of experts in RAM, so the AVX1 CPU
tier is still computing rows; the four-card run puts every expert in VRAM and reads the peers' experts over PCIe. This
is one cold run per cell, not an A/B; a controlled repeat would tell whether the all-on-GPU prefill is the cost.

## Test B

Not run: this host has no 27B pack. The official NVFP4 27B is 21 GB and does not fit a 16 GB card, and no Volta dense
pack was present.
