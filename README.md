<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli: Basalt on NVIDIA V100 GPUs. Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images and video, voice" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=release&color=c2410c" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU: NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20to%2012.9-0b6bcb" alt="CUDA 12.6 to 12.9">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-57534e" alt="Platforms: Windows and Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-57534e" alt="License: MIT"></a>
</p>

<p align="center">
  <b>Your V100 isn't done yet.</b><br>
  A port of <a href="https://github.com/jesdga95/basalt">Basalt</a> to Volta (compute capability 7.0), with a chat page,
  a voice, images and video, and a live monitor.
</p>

<p align="center">
  <a href="#the-models">Models</a> ·
  <a href="#images-and-video">Images and video</a> ·
  <a href="#the-voice">Voice</a> ·
  <a href="docs/voice-tutorial.md">Voice guide</a> ·
  <a href="#recommended-models">Downloads</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#whats-new-in-v014">What's new</a> ·
  <a href="#tested-by-the-community">Community</a> ·
  <a href="#quick-start-windows">Quick start</a> ·
  <a href="#build">Build</a> ·
  <a href="README.fr.md">Français</a>
</p>

Upstream Basalt targets Blackwell (sm_120) only. Lapilli is for V100 cards only (sm_70): for a Blackwell card, use Basalt. One
`basalt.exe` runs seven of Basalt's nine model families on V100 cards, and fine-tunes of them made with Basalt's own converter;
the server keeps Basalt's OpenAI and Anthropic APIs and serves the Lapilli page at `/` (Basalt's dashboard moves to
`/dashboard`). The page's **Images** tab draws, edits and films, with sound, through
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server`, on the same cards. And you can talk to
the model and hear it answer ([The voice](#the-voice)).

*Lapilli are the small fragments a volcano throws out: small pieces of basalt.*

<p align="center"><img src="docs/img/lapilli-chat.png" alt="The Lapilli chat page: a question, the collapsed reasoning and the formatted answer with its table" width="860"></p>
<p align="center"><img src="docs/img/lapilli-images.png" alt="The Images tab: a picture made by Qwen Image 2.1 Turbo from a prompt" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="The Images tab with LTX-2.3 Video: a video with its sound, ready to play" width="462"></p>
<p align="center"><img src="docs/img/lapilli-monitor.png" alt="The Monitor while the model writes: its status, the writing speed, both V100s and the CPU" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="The chat page on a phone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about.png" alt="About: the page's settings with Keep conversations and images on the server turned on, and what the server keeps" width="600"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="The Engine settings card of the Flash-Next: the context length, the image input, the drafts and the same text every time, kept for each model" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="The Experts tab: all 24,576 experts of the Flash-Next, by where they are kept and how much they are used" width="860"></p>
<p align="center"><sub>The chat page and the same page on a phone, with Qwen3.8-Flash-Next on two V100s; a picture made by Qwen Image
2.1 Turbo and a video with its sound made by LTX-2.3, in the Images tab; the Monitor and the Experts tab, all 24,576 experts of
the Flash-Next, while it writes code; About, with the conversations and the images kept on the server; the Flash-Next's Engine
settings card. Screenshots of this build. The page is in English or in French (About, <b>Page settings</b>).</sub></p>

> Based on Basalt 0.6.2 and the 663 upstream commits after it (`main` at `84cc024c`, December 5, 2026).
> Provided as is, without support (see [Support](#support)).

## The models

| | GPUs | Pack | Writing speed | Prompt reading | Quality against BF16 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**<br><sub>35B mixture of experts, 3B active</sub> | **1 × V100** | 45.4 GB, the official pack, or its GPTQ version (see below) | **142** tokens/s with its drafter on a conversation, 180 on structured output | 2,826 tokens/s at 4K, 3,201 at 16K, 3,179 at 32K | KLD 0.08935, same top-1 92.80% (its conversation suite); GPTQ: 0.07026, 93.70% |
| **Qwen3.6-35B-A3B**<br><sub>35B mixture of experts, 3B active</sub> | **1 × V100** | 22.6 GB, the official pack | **279** tokens/s with its drafter on a conversation, 496 on structured output | 6,151 tokens/s at 4K, 5,362 at 16K, 4,522 at 32K | KLD 0.01220, same top-1 96.77% (its conversation suite) |
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1 × V100** | 21 GB, the official pack | **86** tokens/s with its drafters on a conversation, 237 on structured output | 1,208 tokens/s at 16K, 1,086 at 32K | KLD 0.02280, same top-1 93.32% |
| **Inkling 2 Mini**<br><sub>26B mixture of experts</sub> | **1 × V100** | 19.7 GB, the official `DQ8` pack | **137** tokens/s with its DSpark drafter on a conversation, 264 on structured output; **149** and 259 with DFlash 2 | 2,890 tokens/s at 16K, 2,570 at 32K | KLD 0.00290, same top-1 97.82% |
| **DaisyRose-27B**<br><sub>a fine-tune of the 27B</sub> | **1 × V100** | 23.7 GB, converted (see below) | **89** tokens/s with its drafter on a conversation, 208 on structured output | 1,196 tokens/s at 16K, 1,085 at 32K | KLD 0.02475, same top-1 92.31% |
| **Gemma 4 26B A4B**<br><sub>mixture of experts, image input</sub> | **1 × V100** | 18.4 GB, the official pack | **220** tokens/s with its drafter on a conversation, 352 on structured output | 3,918 tokens/s at 16K, 3,234 at 32K | KLD 0.03057, same top-1 96.17% (its conversation suite) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2 × V100 | 192 GB, converted (see below) | **96** tokens/s on code, 62 on prose, with its DSpark drafter | | no BF16 reference for this pack ([see below](#measured-details)) |
| **Qwen3.8-Flash-Next**<br><sub>mixture of experts</sub> | 2 × V100 | 115 GB, `UD-Q4_K_XL` | **136** tokens/s on a long answer with reasoning, 101 on a short one | 1,201 tokens/s at 4K, 1,453 at 16K | KLD 0.04963, same top-1 92.68% |
| **Tinfield-1**<br><sub>a fine-tune of the Flash-Next</sub> | 2 × V100 | 115 GB, converted (see below) | **138** tokens/s on a long answer with reasoning, 99 on a short one | 1,200 tokens/s at 4K, 1,452 at 16K | against the Flash-Next's BF16: KLD 0.04923, same top-1 92.68% |
| **Hy4-flash**<br><sub>220B, 12B active</sub> | 2 × V100 | 159 GB, the official pack | **83** tokens/s on a long answer with reasoning, 92 on code | 826 tokens/s at 16K | KLD 0.20857, same top-1 86.36% |

Measured on one machine: 2 × V100-SXM2 32 GB at their default 300 W power limit (on PCIe 3.0 x16 and x4 links, peer-to-peer
off: see below), Intel Core i9-14900K, 96 GB of RAM, Windows 10, CUDA 12.6, NVIDIA driver 561.17, the packs on an NVMe SSD.
Measured from December 7 to 9, 2026, with the build from this repository, one model after the other through whole nights, in
two sessions where v0.11 ran beside it in alternation (the order turned for the second): each figure is the mean of the two
sessions, and v0.11's figures of the same nights are on the [benchmarks page](docs/benchmarks.md#against-v011). Speeds
measured through the server are the median of three runs; `basalt-bench`'s are its mean of three runs. Quality is Basalt's
own gate (`basalt-bench --kld 100`: 100 chunks through the decode path, against the BF16 reference; for Qwen4-35B-A3B,
Qwen3.6-35B-A3B and Gemma 4, `--quality` on upstream's suite of 417 conversations). Tinfield-1 has no BF16 reference of its
own: against the Flash-Next's, its figure measures how far it is from the Flash-Next in BF16, its fine-tuning included.

## Benchmarks

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/qwen4-dark.svg"><img src="docs/assets/bench/qwen4-light.svg" alt="Qwen4-35B-A3B on one V100: writing and reading, its official pack and its GPTQ version" width="860"></picture></p>
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/a3b-writing-dark.svg"><img src="docs/assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B on one V100: writing speed on eight prompts, Lapilli v0.11 against llama.cpp at 250 W and against NInfer's published figures at 200 W" width="860"></picture></p>

Solid bars were measured here, on the same card, with the same client and the same prompts; hatched bars are another
project's own published figures. The comparison with other engines was measured with v0.11, and v0.12 runs that model at
v0.11's speed or faster ([against v0.11](docs/benchmarks.md#against-v011)). **[All the charts, their tables, their data and
their conditions](docs/benchmarks.md)**, the prompts where another engine is ahead among them · **[How Lapilli runs on a
V100](docs/v100.md)**: what replaces what Blackwell has, what each part brought and what did not help.

## Images and video

The page's **Images** tab draws a picture from a prompt, edits your own pictures, and makes videos of up to five seconds,
with their sound for LTX-2.3. It runs stable-diffusion.cpp's `sd-server` on one card, as a second engine: the cards hold one
engine at a time, so a picture unloads the chat model and starts `sd-server`, and the next chat message stops it and loads
the chat model again. While it draws, the page shows a rough preview and the time left. A video comes back as an MP4 made by
`ffmpeg`, ready to play in the page.

| In the page | What it does | On one V100 | License of the model |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | pictures in 8 steps, and edits from reference pictures | 11.4 s for 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | slower and finer, with guidance and a negative prompt | 101 s for 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | edits your pictures in 8 steps | 55 s for 1024 × 1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | edits your pictures and keeps faces, objects and text as they are | 229 s for 1024 × 1024 | Apache 2.0 |
| **Wan 2.2 Video** | a video from a prompt, or from a start picture | 276 s for 5 s at 832 × 480 | Apache 2.0 |
| **LTX-2.3 Video** | a video **with its sound**, from a prompt or a start picture | 59 s for 5 s at 768 × 512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Times from the click to the finished file in the page, the model already loaded (the second job in a row). The first job
after a chat message, or after a change of model, starts `sd-server` and reads the model's files first: 12 s more
for the Turbo, its files on an NVMe SSD.

**The tab installs its models itself.** The Windows archive includes `sd-server`, built for sm_70, and no image model:
choose a model in the tab, accept its licenses, click **Install**. The server downloads its files from Hugging Face, at the
revisions measured here, checks each one by its SHA-256 and puts it in place; a cut download goes on where it stopped. Each
model has its own license, and so do the text encoders some of them use: read them before you use what they make. Sizes,
licenses, the setup by hand (Linux, your own files) and the server's options: [docs/images.md](docs/images.md).

## The voice

Click the microphone in the chat, and talk. It hears when you have finished, answers aloud, and stops when you interrupt it.
What is said is written in the chat as a typed conversation is, and you can go on typing in it.

**[The voice, step by step](docs/voice-tutorial.md)**: from nothing to a conversation, then to your phone, in ten minutes.

<p align="center"><img src="docs/img/lapilli-voice.png" alt="A spoken conversation in the chat: three questions heard and answered, and the orb of the voice while it speaks" width="860"></p>

Everything runs on your machine, beside the chat model, which does not change: what you said reaches it as a typed message
does. Off, the default, the voice runs nothing.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/voice/how-dark.png"><img src="docs/img/voice/how-light.png" alt="How the voice works: in the browser, the microphone and the loudspeaker; on the machine that runs Lapilli, whose voice it is, whether you have finished, the ear, your model, the voice; 0.7 s from your last word to its first sound" width="860"></picture></p>

| Part | What it is | Where it runs |
|---|---|---|
| The ear | Cohere Transcribe 2.0 (Apache 2.0) | the large one on a V100 the chat model does not use, else the small one on the processor |
| The voice | 27 voices of Pocket TTS (MIT; each voice has its license) | the processor |
| | or 9 voices of Qwen3-TTS (Apache 2.0) | a V100 the chat model does not use |
| The end of a sentence | Silero VAD and Smart Turn for how the voice sounds, the words themselves for the rest | the processor |
| Who it listens to | VoxLock and CAM++ (Apache 2.0): one voice, picked out of the others | the processor |

- **It starts to answer 0.7 s after your last word**, with Qwen3.6-35B-A3B on one V100, the ear on the other and the voice on
  the processor: six questions, from the end of the sentence to the first sound of the answer, 0.70 to 0.78 s, and 1.4 s for
  one that sounded unfinished.
- **The chat model keeps its speed**: that model writes a conversation at 277 tokens/s without the voice, and at 277 with an
  ear, a voice and the filter below all working without a pause on the processor. The Flash-Next, which computes experts on
  the processor too, goes from 97 to 95 beside the filter alone, and to 94 beside the three. On the model's own card an ear and
  a voice would take half of its speed, so the server never puts them there by itself.
- **It listens to you, not to the television.** A microphone hears the whole room: with a French television on, 12 dB under the
  person, 116 of its words were written down each minute, and the answer waited 8 s for it to be silent. The voice mode follows
  the voice that starts the conversation, or yours once you have recorded it in the page (a few sentences, kept on your machine).
  With a recorded voice, all 60 sentences of 12 people were heard over that television, 12% of their words wrong (2% without it),
  and no message came from the television. In a calm room the ear gets your microphone as it is.
- **It lets you think.** "I would like, um..." is not the end of a sentence: it waits. Of 846 requests people spoke to a bank,
  it never took a finished one for an unfinished one.
- **A sneeze is not a message.** Of 2,000 everyday noises, 27 ended in words; of 944 short sentences (80 by people, the others
  by synthetic voices), one was lost.
- **It does not answer itself.** Through a loudspeaker it hears its own voice come back and tells it from yours, so that you
  can interrupt it without a headset. Tried in Chrome and Firefox, in a simulated room.
- **A Wi-Fi that stalls does not end it.** The page notices within ten seconds, opens another connection by itself, goes on
  listening to the same voice, and the answer resumes at the sentence that was cut.
- **French and English**, or either one: each answer is read by the voice of its own language.
- **From a phone**: browsers give the microphone to https pages only, so the server also answers https, at the same address,
  with one switch. On an iPhone, Safari refuses a page's WebSocket when the server made its own certificate: the conversation
  then goes over plain requests, by itself.
- **For your own programs**: OpenAI's `/v1/audio/transcriptions` and `/v1/audio/speech`.

<p align="center"><img src="docs/img/voice/install.png" alt="The Voice card in About: 1, its switch; 2, the licenses to accept; 3, the download; below, the language you speak" width="600">&nbsp;&nbsp;<img src="docs/img/voice/phone.png" alt="A spoken conversation on a phone" width="167"></p>

About, **Voice**, turns it on and downloads what it needs: 1.0 GB for one language, and 2.1 GB more for the large ear. Everything
else, and what each part was measured at: [docs/voice.md](docs/voice.md).

## Recommended models

The packs every figure above was measured with, and where to download them. Each pack has its own license on its Hugging
Face page.

The context length, the image input and the settings that only some models have are set in the page (About, **Engine
settings**) and kept for each model file: without a choice, 65,536 tokens and images on when the pack carries a vision
encoder. The commands below leave them to the page; `--max-context N` or `--vision` on the command line override it. Several
packs can share one server: list them in a config file and switch between them in the page (About, **Models**), as in
[docs/configuration/models.md](docs/configuration/models.md#on-two-v100s). About, **Models**, also downloads the packs below
that the server does not have, builds those that have no ready pack, and adds them to its list without a restart: see
[Downloading models from the page](docs/configuration/models.md#downloading-models-from-the-page).

<p align="center"><img src="docs/img/lapilli-downloads.png" alt="The Models card in About: the model this server has, and the ones it can download, each with its size and the V100s it was measured on" width="600"></p>

### Qwen4-35B-A3B, on one V100

Qwen's mixture of experts of 35 billion parameters, 3 billion active: 40 layers (30 Gated DeltaNet, 10 attention layers with
an indexer), 256 experts of which 8 are chosen for each token and a shared one beside them, thinking and tools, image input,
and the model's own MTP drafter in the pack. Its n-gram table stays on the disk and is read at every token: keep the pack on
an NVMe drive.

Two packs of the same model, at the same speed. Pick one:

- **Qwen4-35B-A3B**: the pack as Basalt published it. Nothing to build.
- **Qwen4-35B-A3B, GPTQ**: the same pack with the experts of Basalt's newer pack, calibrated by GPTQ. Its answers are closer
  to the full-precision model's: over 417 conversations, a divergence (KLD) of 0.0703 against 0.0894, and the same first
  token as the full model 93.7% of the time against 92.8%. It writes and reads at the speed of the first one. About,
  **Models**, builds it from the first pack and about 18 GB of the newer one.

Basalt's newest pack for this model (revision `1b307022` and later) also changes its other weights to formats this release
does not read (int8 dense layers and head, FP8 hyper-connections): use the revisions below.

- **Pack**: `Qwen4-35B-A3B-NVFP4.basalt`, 45.4 GB: the official Basalt pack, revision `48ac2749`
- **Download**: [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (revision `48ac2749`) ·
  [direct
  link](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/48ac27498ea36dbcc56db55fe96eba6b4b05626a/Qwen4-35B-A3B-NVFP4.basalt)
- **Needs**: one V100 32 GB, the pack on an NVMe drive

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4.basalt --gpu 0 --port 8080
```

**The GPTQ pack by hand**: Basalt's converter takes every section of the first pack and the `experts` section of the newer
one (the same size and layout), and notes in the pack's metadata where its experts come from. The page downloads only the
three parts it needs (18.1 GB: the header, the experts and the metadata); by hand, the whole newer pack (34.4 GB) gives the
same file:

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 1b3070221a6b6d8fd40a591049c0db298378ed5f --local-dir checkpoints\qwen4-gptq
.venv\Scripts\python tools\convert\convert.py --sections-from models\Qwen4-35B-A3B-NVFP4.basalt --experts-from checkpoints\qwen4-gptq\Qwen4-35B-A3B-NVFP4.basalt --out models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt --gpu 0 --port 8080
```

The finished pack is 45,373,384,990 bytes (SHA-256 `d3709314…`), the one About, **Models**, builds.

**How close to the full model**: two full-precision references (vLLM and transformers, BF16) agree with each other within a
KLD of 0.023. To tell the engine from the pack, the reference was also run with the weights read from the pack: the rounding
of the weights alone costs 0.072, and the engine adds nothing measurable to it (+0.0001 ± 0.0009). With equal weights, the
V100 engine is 0.016 from the full computation, closer than vLLM. Better answers need better weights: hence the GPTQ pack.

### Qwen3.6-35B-A3B, on one V100

A mixture of experts of 35 billion parameters, 3 billion active: 40 layers (30 Gated DeltaNet, 10 gated attention), 256
experts of which 8 are chosen for each token and a shared one beside them, thinking and tools, image input, a context of up
to 262,144 tokens, and the model's own MTP drafter in the pack.

- **Pack**: `Qwen3.6-35B-A3B-NVFP4.basalt`, 22.6 GB: the official Basalt pack
- **Download**: [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (revision `6db0622a`)
  · [direct
  link](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/resolve/6db0622af0e2027f6537c9e5d48ee537d429d63c/Qwen3.6-35B-A3B-NVFP4.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --revision 6db0622af0e2027f6537c9e5d48ee537d429d63c --local-dir models
bin\basalt.exe serve models\Qwen3.6-35B-A3B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Continued conversations**: a turn continued from the cache reads the reply before it and its new message. The model's own
template leaves the thinking of the earlier answers out of the history, so those tokens are never kept.

### Qwen3.8-27B, on one V100

A dense model of 27 billion parameters: 64 layers (48 Gated DeltaNet, 16 gated attention), thinking and tools, a context of
up to 262,144 tokens, and two drafters in the pack that write several tokens at a time: the DFlash 2 block drafter and the
model's own MTP layer. The engine drafts with the one that keeps more tokens on the text at hand.

- **Pack**: `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21.1 GB: the official Basalt pack (NVFP4 weights, from QUASAR's checkpoint)
- **Download**: [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [direct
  link](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Continued conversations**: a turn continued from the cache reads only its new tokens (1.6 s for a turn after 9,038 tokens,
measured with v0.9; 2.7 s in v0.8); its answer can differ in the last bits from the same conversation read from the start.
With `--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk (every 4,096 tokens,
on one card): the same answer, bit for bit (measured), for up to 4,095 tokens read again (1.2 s more in the measured case).

### Inkling 2 Mini, on one V100

Thinking Machines Lab's mixture of experts: 26.2 billion parameters, 3.4 billion active (128 experts, 8 chosen for each
token), its 12 middle layers run three times for each token, image input, a context of up to 1,048,576 tokens, and a DSpark
drafter in the pack. Basalt's drafter for it is written for Blackwell; Lapilli gives it a V100 path, on by default, with the
same text as without it.

- **Pack**: `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19.7 GB, the official pack at revision `3d27b47c`: the routed experts of its
  last four layers, MXFP8 in the release, hold the same values in Q8_0, which a V100 runs on its dp4a path. The newer `MX8`
  pack keeps them in MXFP8; it is not tested on V100.
- **Download**:
  [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1)
  · [direct
  link](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --vram-reserve-mib 700 --port 8080
```

**The DFlash 2 drafter**: [incoai's block drafter](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) for Inkling, added
to the pack above in a few seconds, in the page (About, **Models**, *Inkling 2 Mini, DFlash 2*) or by hand
([how](docs/configuration/models.md#downloading-models-from-the-page)). The same text: 149 / 259 / 139 tokens/s
(conversation / structured / prose) against 137 / 264 / 118 with DSpark.

**Continued conversations**: a turn continued from the cache reads only its new tokens; its answer can go on differently
from the same conversation read from the start (from the 31st token in the case measured with v0.9). With `--exact-resume`
(on one card), Inkling reads a prompt in fixed chunks of 4,096 tokens counted from its start and the server keeps each
turn's checkpoint on them: the same answer, bit for bit (measured), for about 0.5 s more a turn, and a 10,000-token prompt
read 1.2 % slower.

### DaisyRose-27B, a fine-tune of the 27B, on one V100

RadixArk's [DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B) is the Qwen3.8-27B trained further by reinforcement
learning (Apache 2.0), better than its base on agent tasks according to its authors. It has the 27B's architecture and
tokenizer, so Basalt's converter builds its pack from RadixArk's NVFP4 checkpoint, with the 27B's DFlash 2 drafter, in about
two minutes. A V100 has no FP8: its FP8 attention and Gated DeltaNet weights become Q8_0 at load, so it takes 2.8 GiB more on
the card than the 27B and reads 17% more bytes for each token.

- **Checkpoint**: [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (revision `d7a48599`,
  6 files)
- **Drafter**: [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (revision `50307d4c`)
- **Needs**: one V100 32 GB

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

The finished pack is 23,749,973,433 bytes. There is no BF16 reference for it upstream: the one its quality figure was
measured against was made the same way as Basalt's, from the BF16 GGUF
([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF)) through llama.cpp's `llama-perplexity`.

**Continued conversations**: as for the 27B: 1.6 s for a turn continued from the cache, measured with v0.9 (2.8 s in v0.8); the
same answer, bit for bit, with `--exact-resume` (measured; 1.2 s more in the measured case).

### Gemma 4 26B A4B, on one V100

Google's mixture of experts: 26 billion parameters, 4 billion active, 30 layers (25 of them read a sliding window of 1,024
tokens), image input, up to 262,144 tokens of context, and a drafter in the pack. A V100 has no FP8: at load its FP8
matrices become Q8_0 blocks. Since v0.11 its attention, its prompt's experts and its 8-bit matrices run on kernels of the
V100's own instead of emulated BF16 products, and its drafter picks from an index of the whole vocabulary that knows the
conversation's own tokens.

- **Pack**: `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18.4 GB, the official pack at revision `aec7c37c`.
- **Download**:
  [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) ·
  [direct
  link](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Needs**: one V100 32 GB

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Continued conversations**: on a V100, a prompt read cut in another place gives some of its rows other bits. By default a
turn continued from the cache reads only its new tokens (1.9 s for a turn after 9,290 tokens, measured with v0.9; 3.2 s in
v0.8), and its answer can go on differently from the same conversation read from the start (from the 44th token in the
measured case). With `--exact-resume`, the server keeps each turn's checkpoint where a read from the start cuts a chunk
(every 2,048 tokens): the next turn reads from there, in the same chunks, and gives the same answer, bit for bit (measured),
for up to 2,047 tokens read again (1.3 s more in the measured case).

### DeepSeek-V4.1-Flash Coder, on two V100s

DeepSeek-V4.1-Flash is a mixture of experts: 40 layers of 384 experts, 6 chosen for each token plus a shared one.
ISTA-DASLab's GSQ-RCO Coder is a version for code that keeps 192 of the 384 experts of each layer, in IQ2_XXS; Unsloth's DSpark
drafter writes several tokens at a time. There is no ready-made Basalt pack for it: you build it from the GGUF files (about
184 GB to download, 192 GB once built).

- **Model**:
  [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  (revision `54229d38`): the five parts of `IQ2_XXS/` (72.1 GB), the Engram table `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`
  (110.6 GB) and `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1.0 GB)
- **Drafter**: [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  (revision `dfcee0ec`): `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8.0 GB)
- **Needs**: two V100 32 GB, 96 GB of RAM with 20 GB kept free (its RAM tier is pinned), a fast NVMe SSD

1. Put the five `IQ2_XXS` parts, the `mmproj` file and the Engram table in one folder, the Engram table renamed as the sixth
   part: `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf`.
2. Convert, then add the drafter (the converter reads the GGUF files memory-mapped: about 10 minutes from an NVMe SSD, over an
   hour from a hard disk), then start the server:

```bat
.venv\Scripts\python tools\convert\convert.py --gguf <folder>\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --mmproj <folder>\mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf --out models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt
.venv\Scripts\python tools\convert\convert.py --dspark dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --into models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --undo-dir models\dspark-undo
bin\basalt.exe serve models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 20480 --port 8080
```

The finished pack is 192,059,655,012 bytes, in 14 sections. Its expert ranking for 192 experts, derived from the base model's
by `tools/profiles/derive_pruned_profile.py`, is in `data/profiles/`. A V100 has no FP8: the cache is fp16.

### Qwen3.8-Flash-Next, on two V100s

A mixture of experts: 48 layers (36 Gated DeltaNet, 12 QSA attention) of 512 experts, 10 chosen for each token, an MTP drafter
in the pack, and image input. The experts that do not fit in VRAM are read from RAM, and its per-layer token table is read
from the pack for every token: keep the pack on an NVMe SSD.

- **Pack**: `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 GB (K-quants: the NVFP4 packs of this model need FP4 hardware)
- **Download**: [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [direct
  link](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD
- **Smaller**: `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87.6 GB, same page), run by a user on one V100 16 GB: see [the
  report](docs/community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

### Tinfield-1, a fine-tune of the Flash-Next, on two V100s

badtheorylabs' [Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1) is the Flash-Next trained further for terminal
work and long software tasks (Qwen Community License 1.0). Only its attention, Gated DeltaNet and hyper-connection weights
changed: its experts, routers, head, embeddings, vision encoder and MTP layer are the Flash-Next's. So its pack is its own GGUF
with the Flash-Next pack's drafter and vision sections, and it runs at the Flash-Next's speed.

- **Model**: [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF) (revision
  `ea53c4c6`, six parts, 111 GB)
- **Base pack**: the Flash-Next pack above (its drafter and vision sections are copied into the new pack)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` turns the small matrices this GGUF stores in Q8_0 into the BF16 form the engine reads. The finished pack is
115,250,943,691 bytes; `convert.py --verify` reads it back against the GGUF: every tensor is the same, byte for byte, except
the 483 turned into BF16. `--dry-run` does not work with `--sections-from`: run the conversion itself.

### Hy4-flash, on two V100s

Tencent's mixture of experts: 220 billion parameters, 12 billion active, an Engram table read from the pack as it goes, image
input, and a context of up to 1,048,576 tokens (Tencent Hy License 1.0).

- **Pack**: `Hy4-flash-NVFP4.basalt`, 159 GB: the official Basalt pack
- **Download**: [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [direct
  link](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Needs**: two V100 32 GB, 96 GB of RAM, a fast NVMe SSD. Every expert must fit on a card or in RAM: on 96 GB, keep the
  reserve at 10 GB as below.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 856 --ram-reserve-mib 10240 --port 8080
```

Choose the context you need: without CUDA's virtual memory management (the test machine's V100s, under Windows, have none),
the engine reserves the whole cache at start. There, 262,144 tokens take 3.6 GiB of the first card; 1,048,576 take 14.3 GiB,
which leaves fewer experts on the card and slows writing by about a third.

## Measured details

The figures below are v0.12's, measured from December 7 to 9, 2026 (the conditions are under [The models](#the-models));
"v0.11" is v0.11 measured the same nights, in alternation. More prompts, other lengths, other power limits and other
engines: [Benchmarks](docs/benchmarks.md).

<details>
<summary><b>Qwen4-35B-A3B on one V100</b></summary>

The whole model is on one card, its NVFP4 experts decoded as they are read and its n-gram table read from the pack at every
token. Its drafter is the model's own MTP layer. Two packs, the same engine: the official one and its GPTQ version.

| Against BF16 (upstream's suite of 417 conversations) | Mean KLD | Same top-1 token |
|---|---|---|
| The official pack | 0.08935 | 92.80% |
| Its GPTQ version | 0.07026 | 93.70% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| The official pack, its MTP drafter (the default) | 142 | 180 | 131 |
| Its GPTQ version | 140 | 184 | 133 |

| Prompt reading, tokens/s | 4K | 16K | 32K |
|---|---|---|---|
| The official pack | 2,826 | 3,201 | 3,179 |
| Its GPTQ version | 2,835 | 3,203 | 3,180 |

</details>

<details>
<summary><b>Qwen3.6-35B-A3B on one V100</b></summary>

The whole model is on one card (19.3 GiB), its NVFP4 experts and Q8 matrices decoded as they are read; the experts of a
window are read once for all the rows that use them, a prompt's experts run on Volta's tensor cores. Its drafter is the
model's own MTP layer: each draft is a step of a chain that goes on while one more is worth it, and picks its token from an
index of the whole head.

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 |
|---|---|---|
| Mean KLD (upstream's suite of 417 conversations) | 0.01220 | 0.0119 |
| Same top-1 token | 96.77% | 96.82% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.12, its MTP drafter (the default) | 279 | 496 | 260 |
| v0.11, the same nights | 278 | 496 | 261 |
| Without a drafter (`--spec 0`) | 144 | 141 | 144 |

| Prompt reading, tokens/s | 4K | 16K | 32K | 64K |
|---|---|---|---|---|
| v0.12 | 6,151 | 5,362 | 4,522 | 3,430 |
| v0.11, the same nights | 6,190 | 5,367 | 4,537 | 3,434 |

</details>

<details>
<summary><b>Qwen3.8-27B on one V100</b></summary>

A V100 has neither FP4 nor FP8 tensor cores. At load, the pack's NVFP4 planes become ggml's NVFP4 blocks in place and the
FP8 head becomes Q8_0; the products run on the dp4a path and, for prompts and for windows of five rows or more, on Volta's
own tensor cores. A prompt's products decode the NVFP4 weights to FP16 in slices (exactly) and run as FP16 products on the
tensor cores, with one fixed algorithm, so that a row's result does not depend on the chunk's size; that route is taken
where it takes less time than the integer one (`BASALT_DENSE_HGEMM=0` turns it off). A window's tensor-core products give
the bits of the dp4a ones. The activations stay in 8 bits on the dp4a path, where Blackwell rounds them to 4.

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 (int8 cache) |
|---|---|---|
| Perplexity (BF16: 6.7411) | 6.8298 | 6.826 |
| Mean KLD | 0.02280 | 0.0259 |
| Same top-1 token | 93.32% | 92.89% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.12, its two drafters (the default) | 86 | 237 | 76 |
| v0.11, the same nights | 84 | 235 | 75 |
| Without a drafter (`--spec 0`) | 40 | 39 | 39 |

| Prompt reading, tokens/s | 16K | 32K | 64K |
|---|---|---|---|
| v0.12 | 1,208 | 1,086 | 902 |
| v0.11, the same nights | 1,208 | 1,085 | 902 |

Tokens/s, in tokens of the answer.

</details>

<details>
<summary><b>Inkling 2 Mini on one V100</b></summary>

| | Lapilli, 1 × V100 | Basalt's figures on an RTX 5090 |
|---|---|---|
| Perplexity (BF16: 7.0633) | 7.0727 | 7.0695 |
| Mean KLD | 0.00290 | 0.00305 |
| Same top-1 token | 97.82% | 97.76% |

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.12, the pack's DSpark drafter (the default) | 137 | 264 | 118 |
| v0.12, the DFlash 2 drafter | 149 | 259 | 139 |
| v0.11, the same nights (DSpark) | 138 | 264 | 119 |
| v0.11, the same nights (DFlash 2) | 149 | 260 | 139 |
| Without a drafter (`--spec 0`) | 106 | 102 | 105 |

Prompt reading: 2,890 tokens/s at 16K tokens, 2,570 at 32K (v0.11, the same nights: 2,889 and 2,569): its attention, its
experts and its 8-bit projections on Volta's tensor cores, its loop controllers in FP32. On V100 the experts' L2 read-ahead,
made for Blackwell's large L2, is off.

</details>

<details>
<summary><b>DaisyRose-27B on one V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, same runs |
|---|---|---|
| Perplexity (its own BF16: 6.7646) | 6.8337 | 6.8298 |
| Mean KLD | 0.02475 | 0.02280 |
| Same top-1 token | 92.31% | 93.32% |
| Writing with the drafter, conversation / structured / prose | 89 / 208 / 60 | 86 / 237 / 76 |
| The same, v0.11, the same nights | 88 / 206 / 60 | 84 / 235 / 75 |
| Prompt reading at 16K / 32K | 1,196 / 1,085 | 1,208 / 1,086 |
| The same, v0.11, the same nights | 1,206 / 1,086 | 1,208 / 1,085 |

</details>

<details>
<summary><b>Gemma 4 26B A4B on one V100</b></summary>

At load, the pack's FP8 matrices become Q8_0 blocks (229 matrices, 2.79 GiB). A window's products read them with `dp4a`, its
NVFP4 experts read each matrix once for all the rows that use it; a prompt's attention, experts and 8-bit products run on
Volta's tensor cores. Measured on one card, with its fp16 cache (the default).

| Writing (`basalt-bench -t conv,struct,prose`, seed 7) | conversation | structured | prose |
|---|---|---|---|
| v0.12, with its drafter (the default) | 220 | 352 | 173 |
| v0.11, the same nights | 220 | 351 | 173 |
| v0.12, without a drafter (`--spec 0`) | 115 | 110 | 116 |

| Prompt reading, tokens/s | 1K | 4K | 16K | 32K |
|---|---|---|---|---|
| v0.12 | 4,521 | 4,631 | 3,918 | 3,234 |
| v0.11, the same nights | 4,501 | 4,476 | 3,918 | 3,231 |

Against its BF16 on upstream's conversation suite (417 conversations, `--quality`): KLD 0.03057 ± 0.0015, same top-1 token
96.17% (v0.11: 0.03057, 96.17%; Basalt on an RTX 5090: 0.0293, 96.25%). Its window products are checked on a V100 against
double precision (`q8_blocks_window_test`), each row of a window of 16 giving the same bits as alone.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder on two V100s</b></summary>

Writing, greedy, through the server (the median of three runs after a warm-up): 96 tokens/s on code (a complete Python
class, 512 tokens), 62 on prose (256 tokens), with the DSpark drafter (v0.11, the same nights: 99 and 64; its experts move
as a conversation goes, and a speed with them by 4% from one run to the next). Over twelve prompts, two answers each, in six
rounds against v0.11: -0.34% (-0.54% and -0.14% depending on which ran first).

There is no BF16 reference for this pack. Against the one of the full DeepSeek-V4.1-Flash (384 experts, Basalt's
`dsv41-bf16-base.kld`, base PPL 2.7314), it scores PPL 5.4213, KLD 0.85408 and the same top-1 token 70.29% over the 100
chunks of wikitext-2 (v0.6: 5.4196, 0.85367 and 70.27%). These figures measure what half of the experts removed and IQ2_XXS
cost together on prose, not the pack's own error: the pack is made for code.

This model keeps a faster V100 layout for its Q5_K products, on by default for it alone: with it a row's bits depend on
the width of its window, but its text already depends on where its experts live (on a card or in RAM), run to run.
`BASALT_MULTI_V70=0` turns it off.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next and Tinfield-1 on two V100s</b></summary>

| | Flash-Next | Tinfield-1 | Basalt's published figures for the Flash-Next pack (RTX 5090) |
|---|---|---|---|
| Perplexity (the Flash-Next's BF16: 3.2733) | 3.3224 | 3.2144 | 3.321 |
| Mean KLD, against the Flash-Next's BF16 | 0.04963 | 0.04923 | 0.0496 |
| Same top-1 token | 92.68% | 92.68% | 92.63% |

v0.11, run again the same night with the same command: KLD 0.04900 and 0.04850, the same top-1 token 92.67% and 92.62%.
v0.12 computes these two models a little differently: of the 25,500 tokens scored, 3 and 2 come out identical to the bit.
Token by token, its mean KLD differs from v0.11's by +0.00063 ± 0.00056 and +0.00073 ± 0.00042, its same top-1 token by
+0.00 ± 0.11 and +0.05 ± 0.11 points (one standard error, from the spread between the 100 chunks).

| | Flash-Next, v0.12 | v0.11, the same nights | Tinfield-1, v0.12 | v0.11, the same nights |
|---|---|---|---|---|
| Writing, short answer (256 tokens, temperature 0) | 101 tokens/s | 100 | 99 tokens/s | 103 |
| Writing, long answer with reasoning (1,500 tokens) | 136 tokens/s | 135 | 138 tokens/s | 138 |
| Prompt reading, ~4,200 / ~16,000 tokens | 1,201 / 1,453 | 1,196 / 1,449 | 1,200 / 1,452 | 1,197 / 1,448 |

One prompt run three times says little on two cards: there the text itself can change with the place of the experts, and one
release can write, three times, a text its drafter guesses less well than the other's. Over 24 answers in six rounds against
v0.11: Tinfield-1 +2.2%, the Flash-Next +1.3%.

</details>

<details>
<summary><b>Hy4-flash on two V100s</b></summary>

| | Lapilli, 2 × V100 | Basalt's figures (RTX 5090 and RTX 5060 Ti) |
|---|---|---|
| Mean KLD | 0.20857 | 0.201 |
| Same top-1 token | 86.36% | 86.09% |

v0.11, run again the same night with the same command and the same reserve: KLD 0.21165, the same top-1 token 86.11%. Token
by token, v0.12's mean KLD differs by -0.00308 ± 0.00370, its same top-1 token by +0.25 ± 0.16 points.

NVFP4 costs this model more than the others, on Blackwell as here. Writing: 83 tokens/s on a long answer with reasoning
(1,500 tokens), 92 on code (a complete Python class, 512 tokens); prompt reading 636 tokens/s at 4K, 826 at 16K (v0.11, the
same nights: 79 and 75 in writing, 633 and 819 in reading). Over twelve prompts in two sessions against v0.11: text -0.3%,
code +10.7%, structured output +0.3%, +3.4% in all. Its first card keeps 141 of the 512 experts of each layer, as in v0.11:
its reserve is 856 MiB. Upstream now uses 0.15 GiB less VRAM elsewhere; a 142nd expert would write 0.9% and 1.3% faster over
the same twelve prompts, but would take 12 to 18 ms more to copy per long prompt. Its prompt attention (MLA) runs on Volta's
tensor cores (WMMA); the second card's expert rows are summed for each token in FP16 before they cross the bus.

</details>

On one V100, 156 of the 197 GPU parity tests pass and 31 are skipped: they test paths a V100 does not take and say so
(Blackwell's and Hopper's kernels: FP8, FP4, TMA, block-scaled tensor cores; thread-block clusters; int8 tensor cores; a
fused read the V100 does not run; the caches it refuses), or want a model pack or a second card the run did not give them,
or the driver's virtual memory management. 10 fail (9 in v0.11): five fingerprints recorded on Blackwell, whose bits add in
another order on Volta (their numerical checks pass); three of upstream's tolerances, tighter than the V100 paths (by at
most 6 × 10⁻⁵); one difference on a V100: the GDN mixer split between two cards, wrong in some cases and never taken with
two cards alike; and upstream's new check that a prompt's products give the same bits at every chunk width
(`prefill_width_test`): on a V100 one of its four shapes, 640 × 2560, has no cuBLAS algorithm valid at every width, so it
keeps cuBLAS's choice at each width, as every shape did before. For the models of one card, every row of a product gives the
same bits whatever the width of its window, so a drafter changes the speed, never the answer; on two cards that holds for a
given place of the experts, which by default moves as the model writes (`--adapt-fixed` keeps it fixed). The same goes for
one card when its experts do not all fit on it, as with the Qwen4 at a 1M context (three quarters of them in RAM): an answer
can then change from one run to the next, even with the same seed, unless the model's line in the config file sets
`"adapt-fixed": true`.

**Continued conversations** (measured with v0.8 and v0.9). By default a conversation continued from the cache reads only its
new tokens, the fastest: its answer can differ in the last bits from the same conversation read from its start (a different
cut of the prompt into chunks rounds differently), and each way gives the same answer when replayed. Measured on the second
turn of an 8,000 to 9,300-token conversation: it differs from the 5th token for the DeepSeek Coder, the 23rd for the
Flash-Next, the 25th for Tinfield-1, the 31st for Inkling 2 Mini, the 33rd for the 27B and the 44th for Gemma 4; Hy4-flash
and DaisyRose-27B wrote the same words with other bits. With `--exact-resume`, Gemma 4, the 27B, DaisyRose-27B and Inkling 2
Mini (on one card) cut a prompt in chunks of a fixed size counted from its start and the server keeps each turn's checkpoint
on that grid: a continued conversation then gives the same answer, bit for bit, as the same conversation read from the start
(measured), at a cost: each turn reads again up to one chunk (measured after about 9,000 tokens: 1.3 s for Gemma 4, 1.2 s
for the 27B and DaisyRose-27B, 0.5 s for Inkling), and Inkling reads a 10,000-token prompt 1.2 % slower. The flag changes
nothing for the DeepSeek Coder, Hy4-flash, the Flash-Next and Tinfield-1, and the server says so at start: they keep their
most used experts on the cards and compute the others on the CPU or the second card, and that placement follows the
conversation; the CPU rounds differently from the cards. Frozen, that placement would cost them 13 to 43 % of their writing
speed depending on the model and the task (measured: the Flash-Next -27 % on a long answer, Tinfield-1 -28 %, the DeepSeek
Coder and Hy4-flash -43 % on structured output), so they keep it.

Since v0.11, a turn's checkpoint goes before the start of the answer when the model's template writes that start another way
once the answer is over (Qwen3.6-35B-A3B leaves the thinking of the earlier answers out of the history, Gemma 4 the empty
thinking channel): before, those two read the whole conversation again at every turn
([measured](docs/benchmarks.md#long-conversations)). In an agent's loop, the checkpoints of its steps leave the cache before
the checkpoint of the user's own turn.

## What's new in v0.14

- **You can talk to the model and hear it answer**, in French and in English, all on your machine: [The voice](#the-voice). It
  is off until you turn it on, in About. What listens and what speaks are programs beside the engine, never on the chat
  model's card by themselves. A television in the room is left out: it listens to one voice, yours once you have recorded it.
  [The voice, step by step](docs/voice-tutorial.md), in English and [in French](docs/voice-tutorial.fr.md).
- **https at the same address and port** (`--https`, or the switch in About, **Voice**). Browsers give a page the microphone
  over https only, so a phone needs it. The server makes its own certificate, or takes yours (`--https-cert`, `--https-key`);
  `http://` goes on answering as before. See [docs/running.md](docs/running.md#https-on-the-same-address---https).
- **OpenAI's audio routes** while the voice is on, for any client that speaks that API: `/v1/audio/transcriptions` (text, JSON,
  SRT or VTT) and `/v1/audio/speech` (WAV, PCM, and with ffmpeg MP3, Opus, AAC or FLAC).
- **An answer written beside others is the one it would have been alone.** With several slots (the default under Linux,
  `--max-running` under Windows), an answer whose neighbours had ended went back to the faster solo path, but was read again
  there from its start, prompt included: the time of a whole read, and other roundings than the windows that had written it.
  On a V100, of 80 greedy answers of Qwen3.6-35B-A3B that ended alone, 48 were not the ones the same requests get alone. Now
  it goes on where it was: none of 80, none of 48 drawn with a seed, none of 24 on the 27B.
- **Waiting requests keep their place.** An engine of one slot (the default under Windows) runs one request at a time, and one
  that waited more than ten seconds went back to the end of the line: seven requests ran as 4 5 6 7 1 2 3.
- **Under Windows, a refusal arrives.** A wrong API key or a request too large is answered before the request is read whole,
  and Windows then dropped the answer with the connection: the client saw "connection reset" 6 to 18 times in a hundred, and
  98 in a hundred for a 4 MB request. Now the answer arrives every time.
- **A request can carry a `priority`** (vLLM's field: a lower value goes first, default 0), from b89703001's pull request #17.
  Behind three 33,000-token prompts on the Qwen4, a small question waited 9.8 s instead of 30.8. Without it, the order of
  arrival, the same answers and the same speeds. See [docs/running.md](docs/running.md#concurrent-requests).
- **Three more settings in the page** (About, **Engine settings**), each for the models it is for: the context memory of
  Inkling 2 in 16 or 8 bits (in 8 bits a 524,288-token context fits on one 32 GB V100, against 262,144; prompts are read as
  fast, writing is up to 8% slower, mean KLD 0.0034 against 0.0029); the same text every time for the Flash-Next, Tinfield-1
  and the Qwen4 (`--adapt-fixed`, 2 to 3% slower); under Linux, the model's table in RAM (`--ple-io ram`), for a slow drive.
  And in **Model and engine**, a switch for the daily look for a newer version.
- **speech.cpp for the V100** comes in the Windows archive (`bin\speech.exe`), and the Docker image builds it in a stage of its
  own (`--build-arg SPEECH_CPP=` leaves it out). Two choices of ggml stop it on a V100: the server sets the first one right
  when it starts it, and the second is an option of the build, in [docs/voice.md](docs/voice.md#speechcpp-on-a-v100).
- **The engine's own code is v0.13's, line for line**: the changes are in the server and its page.
- **Lapilli 0.14.0** in About and `/metrics`.

<p align="center"><img src="docs/img/lapilli-settings-inkling.png" alt="The Engine settings card of Inkling 2 Mini, with its context memory in 16 or 8 bits" width="600"></p>

## What's new in v0.13

- **Under Linux, the V100 kernels read the KV pool's cells where they are.** When the card has the driver's virtual memory
  management, a model with a KV pool backs every slot's cells from one pool as its conversation grows (`--kv-pool`, on by
  default). A V100 has it under Linux, not under Windows, where the pool stays off. v0.12's own V100 attention kernels read
  the pool's cells as if each cache were alone: under Linux, the 27B wrote only "!" (reported on Reddit by nebod99, with the
  engine's whole log). The same kernels serve DaisyRose-27B and Qwen3.6-35B-A3B, and Gemma 4's own had the same fault.
  v0.13's kernels read each cell where the pool puts it. Two new parity tests, `gqa_pool_parity` and `gemma4_pool_parity`,
  lay the cells out as the pool does, on any card: they fail with v0.12's kernels and pass with v0.13's. Without the pool,
  as under Windows, the kernels are v0.12's, byte for byte (built with CUDA 12.6 for sm_70 and compared), so nothing changes
  there. We have no V100 under Linux: the pool itself did not run here.
- **Builds with CUDA 12.9 run on a V100.** With CUDA 12.8 and 12.9, v0.12 built the targets that hold Blackwell's FP4
  and FP8 instructions for Blackwell alone, but they also hold V100 kernels (`window_gemm_v70.cu` and the sm_70 paths of
  `q8_gemm`, `fp8_gemm`, `moe_fp4` and `fp4_dense`): a V100 then stopped on "no kernel image" (reported on Reddit by
  FortunaVelutLuna, four V100s under Linux with CUDA 12.9). They build for sm_70 with every toolkit now, their Blackwell
  instructions behind `__CUDA_ARCH__` guards; with CUDA 12.6 and 12.7, as for the Windows archive, the build does not
  change. A build with CUDA 12.9 then ran on our two V100s, under Windows, with 12.9's own runtime on our driver for
  12.6: the GPU tests give the same results as a 12.6 build, the quality gates of eight models give v0.12's figures (the
  DeepSeek within its usual spread), and the answers are the same with and without drafts. CUDA 12.8 was not tried here.
- **An answer wrapped in quotes ends at its closing quote**, a fix from upstream (`149d900ed`, by TrigrD3). When a model
  wrapped an answer of several lines in double quotes, the server took the closing quote for an opening one: the
  end-of-turn marker after it (`<|im_end|>` on the Qwen models) went into the answer as text, and the reply went on,
  sometimes into a new user turn (reported on Reddit by nebod99, with the 27B). Upstream's tests of the rule pass here and
  fail on the old one. It changes only where a turn ends.
- **Under Linux, the drive's speed shows in prompt reading** for the models that read a table from the pack at every token
  (the Qwen4, the Flash-Next, Tinfield-1, the DeepSeek Coder and Hy4-flash): the engine reads it straight from the drive,
  past the file cache (`--ple-io direct`, the default), where Windows goes through the cache. A user read a 24K prompt with
  the Qwen4 at 1,392 tokens/s from one NVMe drive and at 2,862 from a faster one, and at 2,666 with `--ple-io ram`, which
  locks the whole table in RAM at start ([issue #14](https://github.com/chris83-dev/lapilli-v100/issues/14)). `basalt-bench`
  does not show it: it builds its reading prompt from one filler text, cut or repeated to each depth, whose few distinct
  token pairs and triples stay in the engine's row cache (`--ple-row-cache`), so its reading figures are the speed with
  those rows at hand, not on a new text. See [Requirements](#requirements).
- **Inkling 2 reads prompts about three times as fast with an INT8 cache** (`--kv int8`), from Andrew Leech's pull request
  #11: the prompt's attention now runs on the V100's tensor cores, through the kernel the fp16 cache already used, each INT8
  tile turned back to fp16 on the way. On one V100, against v0.12, in two sessions: 1,079 → 2,998 tokens/s at 16K and
  789 → 2,726 at 32K, as fast as with fp16 (2,918 and 2,603). Writing keeps v0.12's speed, with and without drafts. The
  quality gate gives KLD 0.00336, same top-1 97.45%, against v0.12's 0.00342 and 97.60%, and the answers are the same with
  and without drafts. With an INT8 cache the tokens change a little against v0.12, since the sums go in another order; with
  fp16, the kernels are v0.12's, byte for byte. `BASALT_INK_PROMPT_INT8_V70=0` returns to v0.12's kernel.
- **Two fixes from Andrew Leech for setups we can't run here.** Under Linux, a sleep, wake or close that leaves the GPU
  driver's lock uncertain now ends the engine, instead of leaving it locked or taken for awake (pull request #6); the
  driver's checkpoint exists only under Linux, so this never runs on our cards. With `--gpu-mode peer`, the engine loads all
  its kernels at start: loaded on demand, a kernel could make the two cards' threads wait for each other and stall a long
  prompt (pull request #8). Both are checked here to change nothing else: the server's tests give the same results, and the
  speed is the same.
- **A stop ends only the request it names**, from Andrew Leech's pull request #10. Each request in a batch slot now
  carries an identity, and a stop names it: a stop that comes late can no longer end the request that took the slot
  next, and a stop for an empty slot no longer holds back the other slots while one reads its prompt. The server sends
  its stops in an order that already kept the first case away, so this is a guard. The engine's `BGEN` and `BSTOP` lines
  change with it: a program that drives the engine itself must send the identity, as the server and `basalt-bench` do.
  Checked on our two V100s: the batch and stop tests give the same tokens with 2 and 4 slots, with and without drafts,
  the server's tests give the same results, and the speed is the same.
- **On a CPU without AVX2, the image encoder no longer stops at the first picture.** With `--vision cpu`, images go
  through the CPU encoder, whose matrix products are built for AVX2 with FMA and F16C: on a CPU without them it stopped
  on an illegal instruction (reported by Igorxp5, from a test of v0.12 on a Xeon E5-2660 v2, where the experts' CPU tier
  from his pull request runs with AVX alone). It now refuses to start there and says why; `--vision dynamic`, the
  default, or a GPU number reads images on a card. Our CPUs have AVX2, so the refusal did not run here.
- **The page**:
  - **Code in color**: a code block is colored when the model names a language that highlight.js knows, once the block is
    closed; **Copy code** still copies the plain text. highlight.js 11.11.1 comes with the page: nothing loads from the
    internet.
  - **A notice when a newer Lapilli is published.** A minute after it starts, then once a day, the server asks GitHub for
    this project's latest release: one small request, no account, no token, a generic client name, nothing about your
    machine. The page then shows a notice with a button to the release notes; closed, it comes back only for a yet newer
    version. About, **Updates**, says what the server found. Nothing is downloaded or installed: updating stays your own
    step. `--no-update-check`, or `"update-check": false` in the config file's `server` section, turns it off.
  - **Default answers** (About): the sampling (temperature, top-p, top-k, min-p, presence, frequency and repetition
    penalties) and the thinking (effort and budget) of the requests that set none, for every app that uses the server,
    kept for each model and applied without a restart. Each value says where it comes from: the model file, this card, or
    the server's command line or config file, which still win. A request's own value wins too.
  - **Drafts on or off** (About, **Engine settings**): off, the model writes one token at a time, the same answers, more
    slowly.
  - **What the engine runs with** (About, **Engine settings**): every setting of the running engine, its value and where it
    comes from (the config file, the command line, the page, the default, the engine's own choice of cards or the server
    itself).
- **The same answers and the same speed as v0.12 under Windows**, Inkling 2 with an INT8 cache aside (above): the engine
  changes only in the attention kernels above, in peer mode's start, in the identity of batch requests and in the CPU image
  encoder's check. The quality gates of the ten models (the Qwen4 with both packs) give v0.12's figures to the last
  decimal, the DeepSeek Coder within its known spread. Six models give v0.12's answers to the eight prompts of the bench,
  byte for byte, with and without drafts: the 27B, DaisyRose-27B, Qwen3.6-35B-A3B, Gemma 4, Inkling 2 Mini and the Qwen4
  with both packs (112 answers). The writing speeds of the 27B, Qwen3.6-35B-A3B (with and without its drafter),
  Inkling 2 Mini and Gemma 4, and Gemma 4's prompt reading, were measured against v0.12 the same day, in two sessions, the
  order turned for the second: none is slower by more than 0.7% in either session, while v0.12 itself moves by up to 1.4%
  from one session to the next. Qwen3.6-35B-A3B without its drafter, the only one slower in both sessions (by 0.4 to
  0.6%), was measured in four more sessions: over six loads of each engine, their means differ by 0.06% at most, and each
  engine moves by up to 2% from one load to the next.
- **Thank you, Andrew Leech and nebod99.** Andrew Leech, our most tireless tester, sent four of this version's changes
  (pull requests #6, #8, #10 and #11) and does more than anyone to improve the engine; nebod99's reports from Linux led
  to two of its fixes (the KV pool's cells and an answer wrapped in quotes).
- **Lapilli 0.13.0** in About and `/metrics`.

## What's new in v0.12

- **Qwen4-35B-A3B on one V100**, the tenth model: 142 tokens/s on a conversation with its MTP drafter, 180 on structured
  output, 3,201 reading 16K. Two packs to choose from ([below](#qwen4-35b-a3b-on-one-v100)): the official one, and its GPTQ
  version, closer to the full model (KLD 0.0703 against 0.0894 over 417 conversations) at the same speed, which About,
  **Models**, builds from the first and 18 GB of Basalt's newer pack.
- **Basalt up to `84cc024c`** (December 5, 2026): the 701 upstream commits after v0.11's base, among them the Qwen4 family's
  kernels, its vision encoder and its drafters, each conflict read and written down. What upstream runs only on Blackwell
  stays in the sources and is left out on a V100.
- **Every model at v0.11's speed or faster**: the nine models of v0.11 were measured against it the same nights, in
  alternation, in two sessions ([the tables](docs/benchmarks.md#against-v011)). On two cards, where one prompt can give each
  release another text (the experts move while the model writes), over many prompts: Tinfield-1 +2.2% and the Flash-Next
  +1.3% (24 answers, six rounds), Hy4-flash +3.4% (twelve prompts, two sessions), the DeepSeek Coder -0.3% (twelve prompts,
  six rounds: within the noise). On the way, an upstream change made Hy4-flash read long prompts 19 to 31% slower on a V100
  (small launch lists waited behind the expert copies): they are read from mapped memory again, as in v0.11. What else
  Basalt's newer code cost on a V100, and how it was undone without changing a bit of the answers: [What v0.12 changed on a
  V100](docs/v100.md#what-v012-changed-on-a-v100).
- **The answers don't change**: on the eight prompts of the bench, the text with drafts is the text without, letter for
  letter, for the six models of one card (Inkling with each of its two drafters, the Qwen4 with each pack), and the 27B and
  the Qwen4 answer the same in a batch as alone; against BF16, the five models of one card that v0.11 already had give the
  same figures to the last decimal; on two cards, v0.12 computes the Flash-Next, Tinfield-1 and Hy4-flash a little
  differently, and their gates stay within two standard errors of v0.11's, run again the same night ([the
  tables](docs/benchmarks.md#the-answers-dont-change)).
- **`--adapt-fixed`, a new server option, off by default.** On two cards, the adaptive expert tier moves experts between the
  cards and RAM while the model writes. v0.11 applied each move at a fixed point; Basalt now applies it as soon as its copy
  is done. That is faster, but a greedy reply can then differ a little from one run to the next (an expert computed on the
  CPU or on a card rounds differently), with no loss of quality, as the DeepSeek Coder always did. `--adapt-fixed` brings
  back v0.11's fixed points: the same text run after run (Tinfield-1 and the Flash-Next: 24 replies out of 24 over 6 runs; 1
  out of 24 without it), for 2.0% to 3.4% of writing speed (Tinfield-1 -2.0%, still +0.2% against v0.11; the Flash-Next
  -3.4%, which puts it 2.2% under v0.11). Turn it on to compare runs or to test; leave it off for speed.
- **A fix from upstream** (`a8c99e072`, by Jesús Gulfo): on two cards, a long session could stop with "an evicted expert has
  no RAM place". Checked on our two V100s: with it, 0 stops in 24 runs (Tinfield-1 and the Flash-Next, with and without
  `--adapt-fixed`); without it, the Flash-Next stopped in 6 runs of 6 with `--adapt-fixed` (after 18 answers), and in 1 of 6
  without. It costs no speed.
- **Inkling 2 drafts as in v0.11**: upstream's new rule prices a draft window it has not timed yet by the share of experts
  off the cards. On a V100, Inkling 2 lost about 1% in prose; it asks for v0.11's price again (Basalt's CPU-spilled shape).
  The same answers, bit for bit.
- **Hy4-flash keeps 141 experts per layer on its first card**, as in v0.11: its reserve in the catalogue goes from 700 to
  856 MiB. Upstream now uses 0.15 GiB less VRAM elsewhere, which made room for a 142nd expert: about 1% faster in writing,
  but 12 to 18 ms more to copy per long prompt. v0.12 keeps v0.11's 141.
- **Fixes**: one request's answer could depend on the request before it (fixed here and reported upstream, which fixed it
  the same day); a second leak of the same kind on two cards; resume points on two cards; Inkling 2 in `--gpu-mode peer`
  laid out the second card's experts at the wrong step for prompts past 64 tokens (Andrew Leech's fix, from pull request #4;
  a V100 under Windows could not reach that path, and the fix is checked bit for bit).
- **From the community**: a report on four 16 GB V100s with NVLink (pull request #5, [below](#tested-by-the-community)) and
  a note in the tool that compares batched answers (pull request #9), their authors credited.
- **Lapilli 0.12.0** in About and `/metrics`.

The previous releases, [v0.11.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.11.0-v100.1),
[v0.9.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.9.0-v100.1),
[v0.8.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.8.0-v100.1),
[v0.7.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.7.0-v100.1),
[v0.6.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.6.0-v100.1),
[v0.5.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.5.0-v100.1) and
[v0.4.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.4.0-v100.1), stay available.

## What's new in v0.11

- **Qwen3.6-35B-A3B on one V100**, the ninth model: 278 tokens/s on a conversation, 496 on structured output, 5,373 reading
  16K, with the quality of Blackwell (KLD 0.01220 against 0.0119, the same top-1 token 96.77% against 96.82%). On the same
  card at 250 W it writes 1.8 times as fast as llama.cpp with its MTP head (the geometric mean of eight prompts) and reads a
  16K prompt 3.3 times as fast; at 200 W it is ahead of NInfer's published figures for a V100 on every prompt and length
  they give. Every figure, every condition: [Benchmarks](docs/benchmarks.md).
- **Gemma 4 26B A4B, two to three times as fast**: 221 tokens/s on a conversation (v0.10: 107), 350 on structured output
  (109), 173 in prose (96), and its prompts read five times as fast (3,855 tokens/s at 16K, 700 in v0.10). It ran on
  kernels a V100 had to emulate; it has its own now.
- **The 27B writes 16% faster** over thirty-two prompts ([the benchmarks of
  v0.11](https://github.com/chris83-dev/lapilli-v100/blob/v0.11.0-v100.1/docs/benchmarks.md#against-v010)): it drafts with
  two drafters, its block drafter and the model's own MTP layer, best in prose and in the languages the block drafter saw
  little of; the engine takes the one that keeps more tokens on the text at hand.
- **A chat's next turn reads only what is new, on every model**: Qwen3.6-35B-A3B and Gemma 4 write the start of a finished
  answer another way in the history, so the checkpoint of the turn before was no start of the next prompt, and the whole
  conversation was read again at every turn. The checkpoint goes before those tokens now: a short turn after 16,700 tokens
  takes 61 ms on the A3B instead of 2.9 s, after 133,000 tokens, 97 ms instead of 57.5 s; on Gemma 4, after 16,700 tokens,
  112 ms instead of 23.9 s in v0.10.
- **Inkling 2 Mini with the DFlash 2 drafter**: incoai's drafter, added to the official pack in a few seconds (About,
  **Models**, *Inkling 2 Mini, DFlash 2*), 149 tokens/s on a conversation, 259 on structured output, 139 in prose. Several
  requests at once (`--parallel 2`) work with it and with DSpark: the releases before failed.
- **Prompts are read faster**: 1,201 tokens/s at 16K for the 27B (996), 1,207 for DaisyRose-27B (834), 2,892 for Inkling 2
  Mini (1,566), and short turns over a long context answer sooner: 70 new tokens after 133,000 on the 27B, 251 ms instead of
  672 ms.
- **The Flash-Next drafts every token**: its drafter picked from a list that leaves out a tenth of the tokens of a French
  text; it picks from an index of the whole vocabulary now (French +7.9%, code +4.7%).
- **The answers don't change**: on the eight prompts of the bench, the text with drafts is the text without, letter for
  letter, for the five models of one card (Inkling with its two drafters); the quality against BF16 is v0.10's, within the
  noise of each gate ([the tables](docs/benchmarks.md#the-answers-dont-change)).
- **How it works**, what each part brought and what did not help: [How Lapilli runs on a V100](docs/v100.md).
- **Lapilli 0.11.0** in About and `/metrics`.

## What's new in v0.10

v0.10 had no release of its own: these changes ship with v0.11.

- **Basalt of November 30** (`main` at `c4556f21`): the 409 upstream commits since v0.9's base, among them fixes for the
  models split over two cards (Hy4-flash and the Flash-Next: bounds, leaks, races), Hy4-flash's pre-tokenizer and the grammar
  of its tool calls; in the server, a reasoning that reaches its budget wraps up, a tool call written inside the reasoning
  ends it, and sleep and wake controls; and copy drafts for the DeepSeek Coder, which reuses spans already in the
  conversation (`--suffix-draft`).
- **Lapilli is for V100 cards only**: the build targets compute capability 7.0 and refuses any other with a pointer to
  Basalt, which runs on Blackwell; the server checks the card before it starts the image server.
- **The same speeds**: against v0.9 on the same machine, runs alternated (nine a side where it was close), the 27B,
  DaisyRose-27B, Gemma 4, Inkling 2 Mini, the Flash-Next, Tinfield-1 and the DeepSeek Coder write and read as fast (within
  1 %, or faster), and Hy4-flash writes its long answers 4 % faster. Two of Basalt's new defaults cost on the V100 and stay
  off:
  - Basalt reads a long prompt in chunks of up to 65,536 tokens: for the Flash-Next and Tinfield-1 the larger chunk keeps
    about 7 GB more of RAM locked, for a prompt read only 1.4 % faster past 32,768 tokens. Lapilli keeps 32,768;
    `--prefill auto:65536` asks for the larger chunk.
  - Hy4-flash keeps v0.9's drafting: without Basalt's copy drafts it writes code 2.9 % and long answers 3.9 % faster;
    `--suffix-draft 3` turns them on. The DeepSeek Coder keeps them: they do not slow it.
- **The same answers**: Basalt's quality gate (100 chunks against the BF16 reference) gives v0.9's figures to the last digit
  for the 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, the Flash-Next and Tinfield-1; Hy4-flash a mean KLD of 0.20753
  instead of 0.21130 (same top-1 token 86.01 % instead of 86.40 %); the DeepSeek Coder within its spread from one run to the
  next.
- **Caches not ported to the V100 are refused** at start: Basalt's new `--kv k8v5` (the 27B and DaisyRose-27B, the
  Flash-Next and Tinfield-1) and the Flash-Next's new `--kv nvfp4`. Neither the page nor the server offers them.

## What's new in v0.9

- **See your conversations and images on every device.** About, **Page settings**, **Keep conversations and images on the
  server**: off by default (each browser keeps its own, as before); on, the server keeps the page's conversations and the
  Images tab's gallery, and the PC, the phone, any device that opens the page sees the same within a second: it can go on with
  any conversation, and open, save or delete any image or video (the server keeps each one made from the page as its job
  finishes, with a thumbnail it makes). Each browser's own join the server's when it is turned on; turned off, each browser
  goes back to its own and the server keeps its files
  ([docs/running.md](docs/running.md#the-pages-conversations-and-images-in-each-browser-or-kept-by-the-server)).
- **A continued conversation is fast again by default**: a turn continued from the cache reads only its new tokens, 1.2 to
  1.4 s faster than v0.8 after about 9,000 tokens (Gemma 4 1.9 s instead of 3.2, the 27B 1.6 s instead of 2.7, DaisyRose-27B
  1.6 s instead of 2.8); its answer can then differ in the last bits from the same conversation read from the start. v0.8's
  bit-for-bit resume is an option, `--exact-resume`, now for Inkling 2 Mini too (see [Measured details](#measured-details)).
- **Remove a model from the page**: About, **Models**, **Remove** deletes a pack of the model folder after asking, once the
  server has let go of it ([docs/configuration/models.md](docs/configuration/models.md#downloading-models-from-the-page)).
- **The same speeds**: against v0.8 on the same day, runs alternated, Gemma 4, the 27B, DaisyRose-27B, Hy4-flash and the
  DeepSeek Coder write their first turn as fast, Inkling 2 Mini 3.5 % faster (the copy of a turn's checkpoint to RAM now waits
  for the answer's end), and every one reads a full prompt as fast; the Flash-Next and Tinfield-1 keep v0.8's path.
- **About tells only what the server said**: the image input read "no" for a second at the page's start; it reads
  "reading…" until the server answers.
- **Lapilli 0.9.0** in About and `/metrics`.

## What's new in v0.8

- **Gemma 4 26B A4B on one V100**, the eighth model: Google's mixture of experts with image input, its full 262,144-token
  context on one 32 GB card. **106** tokens/s with its drafter on a conversation, 109 on structured output; 699 tokens/s
  reading 16K. Its FP8 matrices run as Q8_0 blocks (a V100 has no FP8), its window attention and its prompt on Volta paths.
  See [Gemma 4 26B A4B](#gemma-4-26b-a4b-on-one-v100).
- **A conversation continued from the cache gives the same answer as read from the start**, bit for bit, for Gemma 4, the
  27B and DaisyRose-27B: the server keeps each turn's checkpoint where a read from the start cuts a chunk, so a turn reads
  again up to one chunk (2,048 or 4,096 tokens; about 1.2 s more in the measured case). The other five can still go on
  differently: see [Measured details](#measured-details).
- **Download the models from the page.** About, **Models**, lists the eight packs this fork measured. **Download** gets one,
  builds it when it is made here (DaisyRose-27B, Tinfield-1, the DeepSeek Coder), checks it byte for byte against the pack
  measured, and adds it to the list without a restart; each step says its speed and the time left. See
  [Downloading models from the page](docs/configuration/models.md#downloading-models-from-the-page).
- **The Images API's address** in About, beside the chat API's.
- **CPUs without AVX2**: the experts' CPU tier runs on a CPU with AVX alone, from Igorxp5's pull request. Not tried here
  (this machine has AVX2); its tests check every entry point on such a CPU.
- **Basalt 0.6.0 and after** (`main` at `148bc449`, 437 upstream commits since v0.7's base): the fork follows upstream again,
  every Volta path kept, with Lapilli v0.7's defaults on two V100s (no `--gpu-mode` needed; the Flash-Next's prompt shares its
  experts with the second card as in v0.7).
- **Inkling 2 Mini** refuses `--kv nvfp4` on a V100 at the start: its windows of two rows or more came out non-finite there.
- **The same results**: the 27B, DaisyRose-27B, the Flash-Next and Tinfield-1 give v0.6's accuracy figures to the last digit;
  Inkling 2 Mini, Hy4-flash and the DeepSeek Coder move by a few thousandths with upstream's changes. Against v0.7 on the same
  day, three runs each, the speeds are the same within ±2 %; Inkling 2 Mini writes 1 to 2 % slower.
- **The parity tests a V100 cannot run say so**: ten of upstream's GPU tests skip there with their reason instead of failing,
  and a new one checks Gemma 4's window products on a V100 (see [Measured details](#measured-details)).
- **Lapilli 0.8.0** in About and `/metrics`.

## What's new in v0.7

<p align="center"><img src="docs/img/lapilli-models.png" alt="The Models card in About: the seven recommended packs on one server, the Flash-Next loaded, Use beside each of the others" width="600"></p>

- **Switch models from the page.** A server started with a config file that lists several packs
  ([docs/configuration/models.md](docs/configuration/models.md#on-two-v100s)) shows them in About, in the new **Models** card,
  one row each: its state, its context and what it reads. **Use** switches to a model: the server unloads the one running,
  then loads the other, and requests wait meanwhile. **Unload** frees the running model's memory on the GPUs; **Load** brings
  it back. Load and Unload are an idea from Igorxp5's fork, adapted here.
- **The page in English or French.** English by default; **Français** in About, **Page settings**, switches it, and the
  browser keeps the choice. About 900 texts in both languages; what the model writes is not translated.
- **A long conversation keeps its text.** The page's **Room kept for the next response** setting now defaults to **Longest
  response, text only**: the thinking adapts to the room left, and the conversation is summarized only when its text no
  longer fits.
- **A container image for the V100**, from wzcl1: the `Dockerfile` builds on CUDA 12.6.3 for sm_70 (CUDA 13 no longer builds
  for Volta).
- **The same engine as v0.6**: the programs in the archive are those of v0.6.0-v100.1, so its accuracy and speed figures
  hold. About and `/metrics` give Lapilli 0.7.0.

## What's new in v0.6

- **Two new model families on Volta.** **Hy4-flash** on two V100s: its MLA prompt attention on the tensor cores, the second
  card's expert rows summed in FP16 before they cross the bus, the experts' L2 read-ahead off on a card with a small L2.
  **Inkling 2 Mini** on one V100: its DSpark drafter on V100, its prompt attention on the tensor cores, the same quality as
  upstream on an RTX 5090.
- **Fine-tunes, converted in minutes** with Basalt's own converter: DaisyRose-27B from its NVFP4 checkpoint, Tinfield-1 from
  its GGUF with the Flash-Next pack's drafter and vision.
- **The 27B reads long prompts faster**: +43% at 16K, from FP16 products on the tensor cores (an idea from
  [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast), Apache 2.0). At the end of its context, it now stops writing
  instead of failing.
- **Images and video**: the Images tab, with `sd-server` as a second engine on the same cards, and its models installed from
  the tab with one click (see [Images and video](#images-and-video)).
- **Engine settings in the page** (About): the context length and the image input, kept for each model file and applied by
  restarting the engine.
- **A long conversation goes on**: when it nears the end of the context, the page leaves earlier thinking out, or replaces
  the oldest turns by a summary; a response that the context cuts goes on in its bubble (**Continue**), as in llama.cpp's
  page. The server continues a conversation that ends with an assistant message (`--prefill-assistant`, on by default).
- **"This page was updated"**: the page says when the server's files are newer than the ones it runs.
- **Basalt 0.5.6**: the fork follows upstream `main` again (515 upstream commits since v0.5's base), with every
  Volta path kept.
- **From the community**: koldfrontier's two fixes, a vision test that builds with CUDA 12.8 and gcc 14.3, and the
  converter's dry run that no longer stops at the `hc8` section.
- **Lapilli's own version**: the About tab and `/metrics` give Lapilli's number (0.6.0) beside Basalt's (0.5.6).

## Tested by the community

People tested Lapilli on their own machines and shared everything. Their figures, as they reported them:

| | Machine | What they ran | Their results |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1 × V100 PCIe 32 GB, Linux (CUDA 12.6.3 in Docker), i9-10940X, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_S`, a 7,242-token prompt, thinking on | **100.9 tokens/s** at 128K context (Strata: 55.6), first token **8.7 s** (22.6); on 2,500+ questions, the same quality as Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1 × V100-SXM2 **16 GB**, Ubuntu 22.04, Ryzen 5 5600G, 96 GB | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, the first 16 GB card | **67.8 / 76.0 / 70.4 tokens/s** writing after 1K / 8K / 32K prompts; prompt reading 497 / 1,033 / 1,174 tokens/s; a stable 16 GB setup |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2 × V100 PCIe 32 GB, one in use | **Inkling 2 Mini** ported onto Lapilli: upstream Basalt v0.5.5 merged with the Volta paths | **69 tokens/s** writing (60.5 at 42K, 44.4 at 165K); prompt 850 tokens/s; 512K context; 5/5 top-1 against llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2 × V100 32 GB, both in use, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 GB | v0.4 and v0.5, Qwen3.8-Flash-Next fine-tunes at Q5_K, two 262K slots | v0.4: two requests at once **69.8 tokens/s each** (Strata: 52.0), longest stall beside a 109K prompt **0.19 s** (7.0); one request 76 (Strata: 86); v0.5 the same speed as v0.4; peer access byte-exact on this board |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2 × V100 PCIe 32 GB (Gen3 x8, peer access on), Ryzen 9 7945HX3D, 96 GB, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, 262K context, two slots, against Strata and sFNX on 966 graded trials | the same quality as the two others (860 passes; Strata 864, sFNX 858); **146.2 tokens/s** on edits and **117.6** on code (sFNX 107.7 / 101.3, Strata 59.5 / 77.1); prompt reading 1,453 tokens/s at 35.8K (sFNX 2,060) |
| **[igorxp5](docs/community/one-v100-avx-only-v0.12.md)** | 1 × V100 PCIe 32 GB, 2 × Xeon E5-2660 v2 (**no AVX2**, no FMA), 112 GB over 2 NUMA nodes (48 + 64 GB, 3 of 4 channels on one), Linux | v0.12, the AVX1 CPU expert kernels in the engine, Qwen3.8-Flash-Next `UD-IQ3_XXS`, int8 KV, 66K context | the CPU expert tier runs on a CPU without AVX2 from the engine itself: **132.6 tokens/s** writing (conv 90.8 / struct 158.7 / prose 81.4), prompt reading 1,050 / 1,081 tokens/s at 16K / 64K, one card at 250 W (v0.7: 135.7) |
| **[themactep](docs/community/v100-16gb-avx-only-v0.11.md)** | 4 × V100-SXM2 **16 GB** (NVLink pairs), Xeon E5-2697 v2 (no AVX2), 121 GiB, Linux | v0.11 with their fork's 16 GB layout, Qwen3.8-Flash-Next `UD-IQ3_XXS`, on one to four cards | peer access byte-exact on every pair over NVLink; writing **39.0 tokens/s** on two cards and **57.2** on three (20.4 on one); prompt reading 833 and 882 tokens/s at 8K |

Thank you, nebod99, ildargiv, Csavoldi, koldfrontier, nkhaooat, igorxp5 and themactep. Lapilli had only ever run on one
machine; you took it to Linux, to a single card, to a 16 GB V100, to a new model, to PCIe pairs with peer access on, to a
CPU without AVX2 and to four cards with NVLink, measured it carefully against other engines and wrote down what others need
to do the same. Every V100 owner benefits from your work.

## Quick start (Windows)

1. Download `lapilli-v100-v0.14.0-v100.1-windows-x64.zip` from the
[releases](https://github.com/chris83-dev/lapilli-v100/releases) and unzip it. It holds `bin\` (`basalt`, `basalt-bench`,
`basalt-probe`, `basalt-vision`, `sd-server` and `sd-cli` for the Images tab, `speech` for the voice), the server, the page,
`data\`, `docs\`, `requirements.txt` and the licences, built for the seven model families; like Basalt's archives, no CUDA
libraries and no Python environment. 2. Install an NVIDIA driver that supports CUDA 12.6 (tested: 561.17), the CUDA 12 runtime libraries on
the `PATH` (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`: the CUDA Toolkit 12.6 to 12.9 installs them) and the
Microsoft Visual C++ 2015-2022 Redistributable (x64). 3. Create the Python environment at the archive's top directory: `py
-3 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. 4. Download a pack and start the server with its
command (see [Recommended models](#recommended-models)), then open `http://127.0.0.1:8080/`. The Images tab is there from
the start: install a model from it. The voice is in About: turn it on there ([step by step](docs/voice-tutorial.md)).

## Requirements

- One or more NVIDIA V100 GPUs: one 32 GB card for Qwen4-35B-A3B, Qwen3.6-35B-A3B, the 27B, DaisyRose-27B, Inkling 2 Mini
  and Gemma 4 26B A4B; two for the DeepSeek Coder, the Flash-Next, Tinfield-1 and Hy4-flash as measured. Tested by users:
  V100 PCIe 32 GB cards, alone and in pairs, one V100-SXM2 16 GB and four with NVLink, with the Flash-Next (see [Tested by
  the community](#tested-by-the-community)).
- Windows 10 or 11 x64, or Linux (run by users with CUDA 12.6.3 in Docker, on Ubuntu 22.04, and on Ubuntu 26.04 with CUDA
  12.8; the build steps below are for Windows).
- CUDA Toolkit 12.6 to 12.9 (CUDA 13 dropped Volta), the Visual Studio 2022 Build Tools (C++), CMake 3.24+, Python 3.10+.
- System RAM and a fast SSD for the experts that do not fit in VRAM. Tested with 96 GB of RAM. The Qwen4, the Flash-Next,
  Tinfield-1, the DeepSeek Coder and Hy4-flash also read a table from the pack at every token (the Qwen4's n-gram table,
  the Flash-Next's per-layer token table, the DeepSeek's and Hy4-flash's engram tables). Under Linux the engine reads it
  straight from the drive, past the file cache (`--ple-io direct`, the default), so the drive's speed shows in prompt
  reading; `--ple-io ram` locks the whole table in RAM at start instead, if the RAM can hold it. Under Windows the reads go
  through the file cache ([docs/platforms.md](docs/platforms.md#windows-limitations)).
- For the Images tab: room on the disk for its models (13 to 40 GB each); the Windows archive includes `sd-server`, and the tab
  installs `ffmpeg` for the videos (on Linux: build `sd-server` and install `ffmpeg`, see [docs/images.md](docs/images.md)).
- For the voice: 1 GB on the disk for one language and 4 GB of free RAM, and a microphone on the device whose browser shows the
  page. No second card is needed ([before you start](docs/voice-tutorial.md#before-you-start)).

## Build

From an *x64 Native Tools Command Prompt for VS 2022*:

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared ^
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build70
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The executables land in `bin\`, built for the seven model families of the ten models in [The models](#the-models)
(DaisyRose-27B and Tinfield-1 are fine-tunes of the 27B and the Flash-Next). `-DBASALT_MODELS` is required since Basalt
0.6.0: a shorter list such as `qwen4exp;qwen35` builds fewer, and `all` also builds ERNIE-5.5-Flash and GLM-5.3-Flash, not
tested on V100. A full build of the seven model families, tests included, took 1 hour 18 minutes on a 24-core i9-14900K with
8 parallel jobs. `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` avoids a duplicate `cudart` at link time on Windows.
`-DBUILD_TESTING=ON` adds the parity tests (`ctest --test-dir build70 -L gpu`). On Linux, users built it with the same CMake
options (see their reports).

## What changed from Basalt

- **Build**: compute capability 7.0 only, the default (any other is refused, with a pointer to Basalt), with CUDA 12.6
  to 12.9 (CUDA 13 dropped the V100).
- **A compatibility layer** (`include/basalt/kernels/volta_compat.cuh`): the newer PTX instructions the engine uses
  (`cp.async`, `ldmatrix`, the `mma` shapes of Turing and Ampere, tf32 and bf16 conversions) get a correct sm_70 equivalent,
  and `griddepcontrol` and the L2 prefetch become no-ops, so the kernels compile and run right on a V100. The kernels that
  need thread-block clusters get V100 versions without them.
- **V100 paths for the hot kernels**: llama.cpp's dp4a path for the quantized prompt products, and their NVFP4 version on
  Volta's tensor cores with the same bits; FP16 tensor-core products for the 27B's long prompts; int8 prompt attention on
  the V100 tensor cores (`mma.m8n8k4`, from Strata); the prompt attention of the 27B, Inkling 2 Mini and Hy4-flash on WMMA;
  hyper-connection reads, the router, the decode experts and the GDN recurrence rewritten for Volta; Inkling's two drafters
  on V100; the DeepSeek indexer without clusters; the expert exchange between two cards tuned for V100. What replaces what,
  why and what each part brought: [How Lapilli runs on a V100](docs/v100.md).
- **Peer-to-peer access is off by default on Volta**: on the test machine, direct copies between the two V100s returned wrong
  data. The copies go through the host instead. `BASALT_PEER_NO_P2P=0` turns peer access back on, at your own risk. Two users
  run it on with PCIe pairs after a byte-exact test passed on their boards (see koldfrontier's and nkhaooat's reports): run
  such a test before you turn it on.
  Qwen3.8-Flash-Next layer-split decode windows and prompt chunks can opt into experimental direct peer VRAM activation hand-offs with
  `BASALT_SPLIT_PEER_HANDOFF=1`, provided the peer access policy also permits them (on Volta, explicitly set
  `BASALT_PEER_NO_P2P=0` or, if unset, `STRATA_PEER_NO_P2P=0`). Otherwise, or when peer access or memory is unavailable,
  the hand-offs use pinned host memory. This applies to pipelined windows too and is not a guarantee of reliable transfers.
- **Server**: the exact resume of a follow-up turn (`--exact-resume`); the adaptive expert tier's moves at fixed points, as
  up to v0.11 (`--adapt-fixed`, off by default); the page's conversations and its gallery kept by the server when asked
  (`/api/conversations/`, `/api/galerie/`); the expert map and the slots' figures on `/metrics` and `/slots`; a request's
  `fit_max_tokens: true` cuts its `max_tokens` to the room the context leaves; a conversation that ends with an assistant
  message continues it; the page's engine settings (`/api/engine-settings`), with the default answers of the requests that
  set none and the drafts switch; once a day, a look for a newer Lapilli release (`--no-update-check` turns it off); images
  and videos through `sd-server` (`/api/images`, and `POST /v1/images/generations`); the voice (`/api/voice`, and OpenAI's
  `/v1/audio/transcriptions` and `/v1/audio/speech`), and https at the same address (`--https`).
- **The Lapilli page** at `/`, with its Images tab; Basalt's dashboard at `/dashboard`.

The `BASALT_*` environment variables added by the port are the A/B switches used while measuring it; their defaults are the
best measured on V100, and they are not meant as settings. A few may help: `BASALT_MMQ_HMMA=0` and `BASALT_ATTN_PROMPT=i8`
put the prompt products and the prompt attention back on their v0.4 paths if a new path misbehaves on your card;
`BASALT_DENSE_HGEMM=0` puts the 27B's long prompts back on the v0.5 path; `BASALT_MULTI_V70=0` turns off the DeepSeek's faster
Q5_K layout (and `auto` turns it on for the other models).

## Not tested

NVLink with peer access on (a user ran it on four 16 GB cards: see their report); the models other than the Flash-Next,
and the Images tab, on Linux; the voice on a V100 under Linux, and on an iPhone; packs other than those above (and `IQ3_S`, `IQ3_XXS` and fine-tunes of the Flash-Next, run
by users); the `MX8` pack of Inkling 2 Mini; ERNIE-5.5-Flash and upstream's other models not listed above; NVFP4 packs
of the Flash-Next family; the GDN mixer split between two cards that are not alike; a CPU without AVX2 (the AVX1 path,
Igorxp5's, run by him on v0.12); a build with CUDA 12.8.

## Support

This fork is shared as is, in the hope that it helps other V100 owners. There is no promise of support or updates. Issues
may be read, but may not get an answer.

## Credits and license

MIT, like Basalt ([LICENSE](LICENSE)). Lapilli stands on the work of others:

- [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (MIT): the engine, its model families and the expert map's
  console, and the fix of the two-card expert tier in v0.12 (`a8c99e072`); TrigrD3's upstream fix of an answer wrapped in
  quotes in v0.13 (`149d900ed`).
- Andrew Leech: Inkling 2's experts on the second card a whole number of weight blocks apart (pull request #4),
  `batch_identity`'s note on the experts' places (pull request #9), the INT8 prompt on the V100's tensor cores (pull
  request #11), the end of an engine whose driver lock is uncertain (pull request #6), every kernel loaded at start in
  peer mode (pull request #8) and the identity of a batch slot's request (pull request #10); Paul Philippov: the report
  on four 16 GB V100s with NVLink (pull request #5). b89703001: the priority of a request (pull request #17).
- [Strata](https://github.com/Niko1221/Strata) by Niko1221 and the Strata contributors (MIT): Basalt's origin, and the V100
  prompt-attention kernel used here.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT): the dp4a prompt products; its page's compaction and
  **Continue**, which the Lapilli page follows.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) by ddominet (Apache 2.0, after geoffwatts' ninfer-v100 and
  Neroued's ninfer): the idea of the 27B's FP16 prompt products.
- [NInfer](https://github.com/ashalliants/ninfer-3090) by ashalliants (Apache 2.0, after Neroued's ninfer): that the
  Flash-Next pack's draft list leaves out tokens of the European languages, and that the DFlash 2 drafter pays on Inkling;
  its page of V100 figures, which [Benchmarks](docs/benchmarks.md) quotes.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) by leejet (MIT): the `sd-server` of the Images tab.
- The voice: [speech.cpp](https://github.com/nyosegawa/speech.cpp) by nyosegawa (MIT), which runs the ears and Qwen3-TTS;
  [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai (MIT) and the people who recorded its voices;
  [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs and
  [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) by the Qwen team (Apache 2.0);
  [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) and
  [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) by Pipecat (BSD 2-Clause);
  [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) by Arbaz Siddiqui and
  [CAM++](https://github.com/modelscope/3D-Speaker) by 3D-Speaker (Apache 2.0), which tell your voice from the others.
  Measured on MInDS-14 (PolyAI), FLEURS (Google), MLS (Vineel Pratap and others) and MediaSpeech (Rostislav Kolobov and
  others), all CC BY 4.0, and ESC-50 (Karol J. Piczak, CC BY-NC 3.0): none of them is in the release.
- The models' authors (Qwen, Google, DeepSeek, Tencent, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI, Lightricks),
  and the packs and files: [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (the 192-expert Coder),
  [Unsloth](https://huggingface.co/unsloth) (the DSpark drafter, LTX-2.3 and other files in GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), [incoai](https://huggingface.co/incoai) (Inkling's DFlash 2), lightx2v
  (the Lightning LoRA), leejet, QuantStack, city96 and mradermacher (GGUF files), jesdga (the Basalt packs).
- [marked](https://github.com/markedjs/marked) (MIT): the chat page's text formatting;
  [highlight.js](https://github.com/highlightjs/highlight.js) (BSD 3-Clause): the colors of its code blocks. Geist font (SIL
  Open Font License).

Every notice is in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Basalt's own README, with its models and documentation, is at
[github.com/jesdga95/basalt](https://github.com/jesdga95/basalt); this repository's `docs/` is Basalt's documentation, written
for Blackwell, with Lapilli's own pages added (the benchmarks, how it runs on a V100, the Images tab, the community's reports).

French: [README.fr.md](README.fr.md).
