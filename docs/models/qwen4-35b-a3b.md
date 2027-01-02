# Qwen4-35B-A3B

Qwen's first Qwen4 release, on the Qwen4-Exp architecture (`qwen4exp`, the one [Flash-Next](qwen38-flash-next.md) runs) at its own
widths. Runs on one V100 with the same command as any model: `basalt serve PACK`. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/qwen4-35b-a3b.md).

## Pack

One `.basalt` file, built from the official BF16 checkpoint ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B))
and RadixArk's DFlash 2 drafter:

- Download: [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (`hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models`;
  (Lapilli) the revision a V100 reads, as [Recommended models](../recommended-models.md#qwen4-35b-a3b-on-one-v100) gives it).
- For cards with room for it (a 96 GB card holds every expert): `Qwen4-35B-A3B-MXFP8.basalt` in the same repository, MXFP8 experts and Q8_0 dense projections, closer to BF16 (KLD 0.0390 against 0.0711) and slower ([precision](../precision/qwen4-35b-a3b.md#8-bit-packs-on-one-ruler)).
  (Lapilli) A V100 refuses it at start ([What's new in v0.16](../whats-new/v0.16.md#upgrading-from-v014)).
- Build it: [model file](../model-file/qwen4-35b-a3b.md).

Routed experts are NVFP4, rounded against statistics of the inputs each expert sees (weighted scales with error feedback); the
dense projections are int8 rows with one FP32 scale each, and the decode windows' output head an int8 copy of the same kind; the
hyper-connections are read as FP8 rows (E4M3, one BF16 scale each); the n-gram table is IQ4_NL, which is most of the file and is read from the
SSD (or from RAM with `--ple-io ram`); the vision tower, the MTP drafter with its draft vocabulary and the DFlash 2 drafter are
inside. Every stage and its quality cost: [precision](../precision/qwen4-35b-a3b.md).

(Lapilli) That is Basalt's newest revision, which a V100 refuses at start: its int8 dense rows, int8 head and FP8
hyper-connections need newer tensor cores. Revision `48ac2749`, the download above, has none of them, nor the DFlash 2
drafter, which About > Models adds ([Recommended models](../recommended-models.md#qwen4-35b-a3b-on-one-v100)).

(Lapilli) On a V100, take Qwen4-35B-A3B, GPTQ 1207: the published pack with better experts and Qwen's drafter of 7 December,
which About > Models builds ([Recommended models](../recommended-models.md#qwen4-35b-a3b-on-one-v100)). The MTP drafter of a
newer pack can also take the place of the one in a pack you have, without a new download of the whole model:
`convert.py --sections-from BASE --mtp-from NEWER` writes that pack. The answers do not change, only how often a draft is
accepted, so how fast they are written: [Updating the Qwen4 MTP drafter](../mtp-graft.md).

Other sources convert with `convert.py --checkpoint`: RadixArk's NVFP4 checkpoint
([RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), calibrated expert scales) keeps its expert codes
and scales, and Qwen's FP8 checkpoint ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), block FP8 experts)
is dequantized and rounded to NVFP4 once.

EXL3 packs are converted locally from ExLlamaV3's EXL3 quants and not published: [model file](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack), [precision](../precision/exl3.md).

### From a GGUF

llama.cpp's GGUFs of this model convert too, and keep the experts in the GGUF's own format. The drafter, its draft vocabulary and
the vision tower come from a pack of the same model, the official one for instance (the revision that
[Recommended models](../recommended-models.md#qwen4-35b-a3b-on-one-v100) downloads):

```sh
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --sections-from Qwen4-35B-A3B-NVFP4.basalt \
    --compat-bf16 --out Qwen4-35B-A3B-Q8_0.basalt
python3 tools/convert/convert.py --verify Qwen4-35B-A3B-Q8_0.basalt --gguf Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
```

- **41 blocks:** these files keep the model's draft layer (next-n) as a 41st block. The converter leaves it out and says so; up to
  Lapilli v0.14 it stayed in the pack, and the engine stopped with `the layer count is not whole groups of 4`.
- **`--compat-bf16`:** the engine reads the hyper-connections' matrices, the GDN's alpha and beta and the n-gram embedding's value
  projection in BF16, and an 8-bit GGUF stores them in Q8_0 (303 matrices in Unsloth's). The option turns them into BF16, with the
  GGUF's rounding. Routers and indexer are kept exactly.
- **Projections in BF16:** ISTA-DASLab's GSQ-RCO files keep `attn_k` and `attn_v` in BF16, for which a V100 has no kernel. The
  converter writes them in Q8_0, as the projections of the other packs are, and says so; up to Lapilli v0.18 the pack was made and
  the engine stopped with `blk.3.attn_k.weight is not served natively`. It does the same with projections in Q2_K, Q4_1 or IQ1_S,
  and says how much room they take (Q8_0 is 3.2 times the size of Q2_K). A projection in MXFP4, MXFP8 or NVFP4 is refused before
  anything is written: take a GGUF in another type.
- **The `IQ3_XXS` of those GSQ-RCO files on one V100** (300 W, measured with v0.19): a pack of 30.0 GB with an IQ4_NL n-gram table, of
  which the experts take 11.3 GiB. With a context of 36,864 tokens the engine holds 15.0 GiB of the card. It writes 131 tokens/s on a
  conversation, 174 on structured output and 124 on prose, and reads a prompt of 16,384 tokens at 4,988. Against BF16, over the suite
  of 417 conversations: a mean KLD of 0.1617 and the same first token 90.17% of the time (the official NVFP4 pack: 0.0892 and 92.85%).
- **Not `--mtp-source`:** `mtp_fetch.py` downloads Flash-Next's draft layer, which is 2,560 values wide. The converter refuses it here.
- **Size:** Unsloth's `Q8_0` (60.0 GB) makes a pack of 61.5 GB, of which 34.2 GB are the 8-bit experts: more than one 32 GB card
  holds, so the rest stays on a second card or in RAM.

### Community STQ packs

Upstream's community publishes trellis-coded packs for cards of 6 to 24 GB (STQ, 2.00 to 4.00 bits a weight). They hold their dense
matrices as int8 rows and their hyper-connections as FP8 rows, which need newer tensor cores: a V100 refuses them at start with a
sentence that says so. Its own 32 GB hold the NVFP4 pack whole.
## Architecture

40 layers (30 gated delta-net, 10 QSA sparse attention with an indexer), hidden size 2,048, 16 attention heads (2 KV heads of
256), 4 hyper-connection streams of rank 256, a per-layer n-gram embedding (PLE) on the second layer, and 256 routed experts per
layer (top-8) plus one shared expert. Partial rotary (a quarter of each head) with interleaved M-RoPE, native context
1,048,576. The pack's shape is the engine's `kA3b`: its kernels are built per shape, as Flash-Next's are.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`), and the server renders conversations with Qwen's own
encoder (`encoding_qwen4.py`, in `serve/models/qwen4_encoding.py`) rather than the compatibility Jinja template: tool
schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) in the system turn.
The serve frontend already accepts the client effort spellings `none` and `disabled` (off), `medium` (high), and `max`,
`maximum` and `extreme` (xhigh), and lets `enable_thinking: false` win over an effort; Qwen4 maps those onto the
encoder's `off`, `low`, `high` and `xhigh` levels (`minimal` is thinking off, the model has no such level).
The encoder can append the [Qwen Sharp](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates) terse block
to the last leading client system message (trimmed content, two newlines, the block), or as its own system turn after
the effort/tools turn when none leads: `chat_template_kwargs.terse: true` asks for it, off by default; the server's
`--terse` (config `"terse": true`) makes it the default for requests that set no `terse` switch. The Sharp card reports
answers about 37 % shorter and thinking 21 % shorter with the block, and lists MMLU-Pro 86.3 -> 81.7 with it on.
If the server cannot identify the Qwen4 protocol from the pack's metadata and the pack has no chat template, it reports
that it uses the bundled compatibility template. The protocol can also be inferred from the pack's pre-tokenizer.
With thinking on, that template defaults to `xhigh` reasoning effort; the Qwen4 encoder defaults to `high`.
The prompt is tokenized segment by segment, as the model's tokenizer reads the encoder's output: message text is data
(a control tag in it stays text) and no token spans two segments. Replies are read by token id, as the model's own
parser reads them: only the model's own tokens `</think>`, `<tool_call>` and `</tool_call>` end the thinking or open and
close a call, so the same characters written as ordinary text (prose about tool calling) stay text. When the request
offers no tools (including `tool_choice: "none"`), even a call written with the model's own tokens stays in the reasoning
or answer as text. With tools enabled, a call written inside the thinking runs when the thinking ends on it. If the
thinking continues after the call, the call stays in the reasoning as text. Generation stops on both `<|im_end|>` and
`<|endoftext|>`. Sampling defaults are the checkpoint's `generation_config.json` (temperature 1.0, top-p 0.95, top-k
20); request fields win.

With `reasoning_effort: "none"`, the prompt closes the thinking block. Any explanation the model writes
afterward appears in `content`. The parser cannot tell an explanation from a quotation by its wording.
For a separate reasoning channel, try `"low"` and validate the answer before parsing it.

## Images and video

Images need `--vision dynamic`, which (Lapilli) `basalt serve` picks by itself for a pack with the image encoder
(`--vision off` turns it off). Each image takes 64 to 16,384 merged tokens
(the processor's `longest_edge` is 16,777,216 pixels). The encoder releases its workspace between requests.
The following limits apply to still images only.

- In [tensor mode](../configuration/gpus.md#tensor-mode) both cards keep their expert weights. The encoder allocates
  free VRAM on the second card for each image. It keeps the vision weights on the card when they fit alongside the
  requested canvas. When space is tight and the host weights are page-locked, it can instead load two layers at a time,
  copying the next layer while the current one runs. This leaves more room for pixels. A larger canvas can take longer
  to encode and add more prompt tokens. If the largest image would not fit at startup, larger images are scaled
  down to what does, and a warning gives that limit in merged tokens and square pixels. Lower `--max-running` or
  `--max-context` to read them at full size. The limit is set once per start.
- Otherwise the encoder borrows expert-cache slots on the main card. If the full cache holds only a smaller canvas,
  a startup warning gives the limit in merged tokens. Only images that exceed it are scaled down. This limit stays
  fixed across turns. The encoder can reclaim spare KV backing while preserving resident tokens and active decode
  windows. If the live slots still cannot hold the image, the request fails. On a layer split the encoder returns
  the slots before a window reads, and the picture's rows go across both cards.

A video takes up to 12,288 merged tokens over all its frames by default (the video processor's own budget), sampled at 2
frames a second; `--video-max-tokens` sets another budget, up to 262,144. Qwen's long-video setting (`longest_edge`
469,762,048, about 224k video tokens) is `--video-max-tokens 229376` with a context to hold it.

## Settings

Given on the command line or in a config file ([configuration](../configuration/index.md)):

| Setting | What it does here |
| --- | --- |
| `--ple-io direct` or `ram` | `direct` (the default) reads the n-gram table's rows from the SSD, so it takes no RAM of its own; `ram` locks the table in RAM at start and reads its rows faster. A rotational disk needs `ram`. |
| `--kv` | `fp16` (default), `int8` (recommended) or `k8v4` (accepted as on Flash-Next, not measured on this model). (Lapilli) `nvfp4` and `k8v5` are not ported to the V100: the start stops with a sentence naming the three that run. |
| `--max-context` | Default 8,192 ((Lapilli) 65,536 under `basalt serve`), up to 1,048,576. |
| `--drafter`, `--spec` | `mtp` (on a V100 the default when the pack has one), `dflash2` (the default for a pack without an MTP) or `dmtp` ((Lapilli) refused on a V100, which lacks the tensor cores of its products); neither block drafter runs with a layer split; `--spec` default 8, `0` turns drafting off ([drafting](#drafting)). |
| `--max-running` | The most requests that run at once, 1 to 64, default 1 (continuous batching: every slot's cells and state come from the KV pool; the batch windows are sized for N). |
| `gpu`, `gpu-mode`, `gpu-share` | Cards and what they do together: `peer` and `split` as on Flash-Next, and the server's `pool` (one engine per card). One card by default. (Lapilli) `tensor` is refused on a V100. |
| `--vision`, `--video-max-tokens` | Images and video ([images and video](#images-and-video)). |

```sh
bin/basalt serve Qwen4-35B-A3B-NVFP4.basalt --kv int8 --max-context 262144 --ple-io ram --vision dynamic
```

## Memory and cards

- **One card:** on a 32 GB card every expert is resident, and the n-gram table's rows are read from the SSD as they
  are needed (`--ple-io ram` locks the table in RAM instead, which reads its rows faster and takes the RAM).
- **16 GB cards:** the experts that do not fit stay in RAM in the shared expert tier, with the adaptive swaps placing the
  ones a conversation uses. (Lapilli) Basalt's measurements, on Blackwell. On an RTX 5060 Ti alone (`"gpu": "1"`) drafting, images, video, tools and parallel slots all
  run. The shipped profile (`data/profiles/qwen4exp-40x256.prof`) was learned on that card.
- **Context:** `--max-context`, default 8,192 ((Lapilli) 65,536 under `basalt serve`), up to 1,048,576. `--kv` default `fp16`; `int8` (recommended) or `k8v4` ((Lapilli) `nvfp4` is not ported to the V100).
  `--kv-resident N` keeps N cells in VRAM and the rest in pinned RAM ([KV cache formats](#kv-cache-formats)).
  (Lapilli) `--kv-disk DIR`, which streams the remaining K/V blocks from disk in Basalt, is refused here: a prompt's read takes them
  from their copy in RAM.
- **Slots:** one request runs at a time unless `--max-running N` asks for up to 64, each slot's cells and recurrent state
  from the KV pool ([running](../running.md#concurrent-requests)). Requests beyond the slots queue
  and are admitted as the pool has room. `--kv-pool N` or `full` holds that much of the pool's KV from the end of the start.
  (Lapilli) Without the driver's virtual memory (a V100 under Windows) each slot holds its whole context from the start, so
  `--kv-pool` adds nothing there ([platforms](../platforms.md#windows-limitations)).
- **Several cards:** the engine is Flash-Next's, so `gpu-mode peer` (experts over up to 4 cards, prompt layers too but (Lapilli) not on
  V100s) and `split` (up to 8) take the same flags as there. A peer also takes the experts the elastic KV pushes off the
  main card: its room past the experts the main card lacks holds copies of the main card's coldest experts, so a long context's KV does not
  move those experts to the CPU ([GPUs](../configuration/gpus.md#peer-mode)); (Lapilli) the elastic KV needs the driver's virtual
  memory, which a V100 does not have under Windows ([platforms](../platforms.md#windows-limitations)). The DFlash 2 drafter runs beside a peer as it
  does on one card, but not with a layer split, where the MTP drafts (in Lapilli its taps would come from a prefill that Lapilli does not
  keep). The server's
  `gpu-mode pool` runs one single-card engine per card, each needing room for the model and its KV cache, with `--max-running`
  per card ([GPUs](../configuration/gpus.md#request-pooling)).
- **Tensor mode:** (Lapilli) `gpu-mode tensor`, every layer and every expert split between two cards, is refused on a V100: Basalt
  runs it on two sm_120 cards ([GPUs](../configuration/gpus.md#tensor-mode)).

(Lapilli) Basalt's measurements, on Blackwell.
On two 16 GiB RTX 5070 Ti cards at 250 W each, the stock NVFP4 pack on v0.7.2 read a 519,647-token cold prompt at
13,389 tok/s when the worker logged `do not fit CUDA1's slots; read on CUDA0`. With more expert slots on the peer,
the worker assigned it layers 20–39 and read the same prompt at 24,067 tok/s. Median time to first content fell
from 39.27 to 21.75 s across three paired runs at the same 524,288-token capacity. GPU order, expert placement,
n-gram residency and drafting settings changed together. In a separate native decode comparison, conversation and
structured output gained 4.0% and 15.2%, while prose lost 2.6%.
[Both configurations, per-run measurements and reproduction steps](https://github.com/jemo19/basalt/tree/5ecca56057ccebaf23d373755b5a5ff0f76513e1)

### Direct n-gram row cache

On one card with NVFP4 experts partly in pinned RAM, `--prefill auto` can split a prompt that fits in one
chunk. For more than 16,384 tokens, the first chunk takes up to half the tokens, at most 16,384. While the
GPU processes it, the reader fetches the second chunk's n-gram rows. This needs the streamed NVFP4 path
at 8,192 rows and a fully pinned RAM copy covering the prompt loan and the cache slots taken by KV.
`--ple-io ram`, `--reproducible`, a fixed chunk size and `auto:N` skip this split. Chunk boundaries
can affect [rounding and decode quality](../precision/qwen4-35b-a3b-prefill.md). (Lapilli) A V100, which has no FP4 products, never
splits a prompt this way.

With `--ple-io direct`, `--ple-row-cache N` sets a per-reader limit rounded down to a multiple of eight.
The index costs eight bytes per slot. Row storage grows in blocks of up to 4096 rows as requests arrive.
Each group of eight slots evicts its least recently used row. Eviction reuses storage and closing the reader
releases it. Set the limit to zero to skip caching.

## Drafting

On by default (`--spec` default 8; `--spec 0` turns it off). On a V100 the pack's MTP drafts, with a layer split too; its
DFlash 2 block drafter, when it has one, drafts with `--drafter dflash2` on one card or beside a peer (below), and by default only
in a pack without an MTP. Greedy output is bitwise the same
with drafting on or off. The converter gives the drafter a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`, the
`mtp/draft_vocab` section): its draft steps score those tokens' head rows, plus the conversation's own tokens that the list
lacks, instead of the whole 248,320-row head: an int8 head (`head_i8`, Basalt's newest revision; (Lapilli) not the one a V100 reads) or a Q6_K one is read in place
through the list, other heads from a copy of those rows. A pack converted without it drafts over the whole head and is
slower.
`--draft-vocab FILE` replaces the pack's list at load, without converting again. FILE holds int32 token ids in the
converter's `--draft-vocab` form: a base tier in strictly ascending order, then optionally an added tier in strictly
ascending order, no id twice, and at least 1,024 vocabulary tokens left out. It is read and checked once at start (a
malformed file is refused even with drafting off). The MTP scores the base tier and its 512 context rows, and the added
tier too for 32 rounds after a window holds one of its tokens; the block drafters (DFlash 2, DMTP) score the base tier
and their 1,024 context rows. A drafter whose head scores the whole vocabulary (a block drafter without the int8 head,
the MTP's whole-head diagnostic modes) refuses the flag. Each draft step reads one head row per listed token, so a
shorter base tier makes the steps cheaper; tokens it lacks are proposed only from the context rows. Greedy output and
a seeded reply are the same with any list; other sampled output keeps the model's distribution.

`--mtp-window` limits MTP attention to the last N cells (default 32768, or 0 for every cell). A window shorter than the
configured context can keep the draft KV in a GPU ring backed by pinned host RAM, independent of the target's
`--kv-resident` setting. The ring also holds the cells written ahead of the current token and, with per-slot stores,
rollback history. If Basalt cannot pin the host copy, it keeps the draft KV in VRAM.

A whole working draft KV can grow elastically when the session supports elastic KV and there are no per-slot draft stores.
With per-slot stores the working KV is backed at startup, even when the stores and the target KV start smaller. When
the full int8 draft KV is backed, budget about 1.2 kB per configured cell (about 1.16 GiB at 1,048,576 cells). The
startup line beginning with `load: kv draft` reports the draft bytes backed at load.
With two or more slots, INT8 draft KV whole in VRAM (no draft window shorter than the context, no KV streaming) and
virtual memory management, each slot's draft store shares the working draft KV's address ranges: a slot whose store
holds the cells a draft round reads drafts there in place instead of copying its pages into the working KV and back.
The working draft KV is fully backed at startup. Each slot's codes and scales grow and shrink with its sequence,
rounded independently to allocation granules. The startup line beginning with `mtp: draft K/V:` reports the working
bytes and page tables.
On one GPU with every target expert resident, eligible slots share a draft pass so its layer weights are read once for
several slot rows. Other placements continue drafting slot by slot.

RadixArk's DFlash 2 block drafter ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2),
0.8 GB of BF16 as released, stored rounded in the pack) joins a pack as its `dflash2` section. On a V100 the MTP stays the default, and `--drafter dflash2` takes the block drafter
(below):

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

It reads five target layers, each as the next layer's block input (the hyper-connection read's mixed rows), and drafts a
causal block of 7 tokens in one pass, its selector picking the path through the target head's top 16 candidates. With
the pack's draft vocabulary its head scores the list's base tokens and 1,024 context rows (the tokens the list lacks
that the conversations used: each draft's anchor, a prompt's latest 768) instead of every row, and its selector holds the
listed tokens' rows on the card. The other tokens use the full codebooks in pinned host memory. If the verifier runs
out of pinned memory during startup, Basalt tries to move the full tables to the main card (about 243 MiB on the
NVFP4 pack) and retries the failed allocation once. The table values stay the same. (Lapilli) Basalt's measurements, on Blackwell. It is
much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a window) and a little slower on prose.

On a V100 (Lapilli) the MTP stays the default when the pack has both, and `--drafter dflash2` takes the block drafter: there it
writes structured output 59 to 61% faster than the MTP and prose 5% slower, and reads a prompt of 4K, 16K and 32K tokens at 4,815,
5,023 and 4,960 tokens/s (the MTP: 5,170, 5,086 and 4,976). One V100, the NVFP4 pack
with the drafter added, `--kv` default, tokens/s (MTP / DFlash 2): conversation 146 to 147 / 150 to 151, structured output 185 to 187 / 297 to 298, prose
134 to 135 / 128. Its projections run as int8 codes made at load (`--exp df2_cols=0`: the pack's own forms, which a V100 does not run).
The answers are the same with either drafter and with none.
About (the ⓘ button at the end of the tabs) > Models builds this pack ("Qwen4-35B-A3B, DFlash 2": the Qwen4-35B-A3B pack
with the drafter added) and starts it with `--drafter dflash2`; Qwen4-35B-A3B stays the one advised.

(Lapilli) A DMTP drafter (`convert.py --dmtp DIR --into PACK --undo-dir UNDO`) joins a pack the same way, but a V100 does not run it: it lacks the tensor
cores of its products. A pack that has one drafts with its MTP there.

## Speed

(Lapilli) Basalt's description, on Blackwell: a V100 has no FP4 or int8 tensor cores and runs these products on its own kernels.
Decode windows run the experts on the card with 16-bit activations on the tensor-core tiles, with or without experts spilled,
and a peer card runs its experts on the same tiles. The experts the CPU computes, and the main card's share beside a peer or
a layer split while experts spill, read 8-bit activations (q8_1, one scale per 32 values), which measures the same on quality
suite v2 ([precision](../precision/qwen4-35b-a3b.md#activations)). Prompt reads of 1,024 tokens or more run them as
FP4 products.

Even for one greedy request, changing which experts fit in VRAM can change the text. The CPU and GPU round differently,
so moving a selected expert can change which token wins. For [quality comparisons](../precision/quality.md), keep the
same expert profile and `--expert-cache` size and use `--adapt-swaps 0` on a single card. With experts spilled, a wide
batch can also run an expert on the card that would run on the CPU alone ([continuous batching](../architecture/continuous.md)).

(Lapilli) Basalt's measurements, on Blackwell.
RTX 5090 at 400 W, `--kv int8`, `--ple-io ram`, `--max-context 262144`, one request at a time (`bench.sh`, the second of two runs).
Decode, tok/s:

| Test | Drafter off (`--spec 0`) | MTP (`--drafter mtp`) | DFlash 2 (`--drafter dflash2`) |
| --- | ---: | ---: | ---: |
| Conversation | 313 | 392 | 445 |
| Structured output | 313 | 529 | 1,080 |
| Prose | 313 | 346 | 369 |

Prompt read, tok/s (one request through the server, the second of two):

| Prompt | tok/s |
| --- | ---: |
| 16K tokens | 32,715 |
| 32K tokens | 31,173 |

Concurrent structured-output requests of 4096 tokens each (DFlash 2, `--max-context 16384`), aggregate tok/s while all run:

| Requests | 1 | 4 | 8 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,059 | 2,398 | 3,386 | 5,581 |

### KV cache formats

(Lapilli) Basalt's measurements, on Blackwell; a V100 does not take `nvfp4` (not ported).
`--kv nvfp4` (E2M1 codes, an E4M3 scale per 16 values, Hadamard-rotated) runs on the tensor-core attention for verify and batch windows, so it takes batch windows and all 64 slots (`tools/batch_identity.py` holds at 2, 16 and 64 slots). It is opt-in: about +0.004 to +0.008 KLD against int8 on quality suite v2 ([precision](../precision/qwen4-35b-a3b.md#kv-cache)). RTX 5090, Qwen4-35B-A3B NVFP4 pack, tok/s as int8 then NVFP4:

| Test | int8 | nvfp4 |
| --- | ---: | ---: |
| Conversation | 494 | 540 |
| Structured output | 1,157 | 1,177 |
| Prose | 407 | 403 |
| C=1 / 4 / 16 / 32 concurrent | 918 / 2,151 / 4,311 / 5,220 | 972 / 2,207 / 4,315 / 5,291 |
| C=64, steady / whole run | 5,222 / 4,155 | 5,198 / 4,934 |
| Deep decode, 128K / 500K / 1M | 387 / 383 / 288 | 422 / 377 / 291 |
| Cold prompt read, 128K / 500K / 1M | 29.6K / 23.2K / 18.1K | 31.6K / 24.9K / 19.4K |

The cells a little below int8 (prose, C=64 steady, 500K) differ in acceptance, not speed: the time per window is equal or lower.

`--kv-resident N` streams the cache from pinned RAM. With `nvfp4` the streamed cache takes the fused decode prelude and its slots share batch windows (the resolve runs on parallel blocks, PDL-linked), and its output is bitwise the resident cache's. Streamed `nvfp4` on the same card at 32K: structured output 1,152 tok/s against 1,178 resident, and 16 concurrent requests 4,359 against 4,488. At 128K and 500K it is 7 to 9% below resident (the PCIe page copies) and frees 2.7 GiB at 500K. Streamed `fp16` and `k8v4` still take turns.
