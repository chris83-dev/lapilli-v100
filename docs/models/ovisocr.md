# OvisOCR2 and OvisOCR3

(Lapilli, V100) 0.8B OCR and document models built on Qwen3.5-0.8B, one page image to text. They run on the `qwen35` architecture, the same [dense stack](qwen38-27b.md#architecture) as Qwen3.8-27B: 24 layers, 3 gated delta-net layers to 1 gated attention layer, width 1024, and the Qwen3-VL vision tower. Tested on a V100-SXM2-16GB.

## Pack

Build it from the BF16 checkpoint ([ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3), [ATH-MaaS/OvisOCR2](https://huggingface.co/ATH-MaaS/OvisOCR2)); 1.45 GiB, no GPU needed:

```sh
hf download ATH-MaaS/OvisOCR3 --local-dir OvisOCR3
python3 tools/convert/convert.py --checkpoint OvisOCR3 --out OvisOCR3-Q8_0.basalt
```

The projections, FFN and output head become Q8_0; the vision tower is stored as in the checkpoint. The checkpoints ship no drafter, so there is no speculative decoding.

## Running

```sh
bin/basalt serve OvisOCR3-Q8_0.basalt --vision dynamic --max-context 32768 --max-running 16 --reasoning-effort none
```

The engine alone needs `-DBASALT_MODELS=qwen35` ([building](../building.md)).

| Flag | What it does |
| --- | --- |
| `--vision dynamic` | The default for a pack with an image encoder, unless overridden. Of the other [vision modes](../running.md#vision---vision), a GPU number scales images to at most 4,096 tokens and `cpu` does not start with these models. |
| `--reasoning-effort none` | Turns thinking off for requests that do not say. Without it the server thinks first, which doubled the output tokens on a test page. A request can send `"reasoning_effort": "none"` or `"chat_template_kwargs": {"enable_thinking": false}` instead. |
| `--max-running N` | Pages read at once, 1 to 64, default 1 ([concurrent requests](../running.md#concurrent-requests)). |
| `--max-context N` | Per request, image tokens and output together. The default 8,192 is too small for large pages. |
| `--kv` | `fp16` (default) is the one tested. |

With several cards, `--gpu 0,1 --gpu-mode pool` runs one engine per card ([request pooling](../configuration/gpus.md#request-pooling)). Image requests start with the same bytes, so the router fills one card's slots before using the next: set `--max-running` per card to about half the pages in flight.
The vision tower's BF16 weights are stored in the pack as supplied. Its matrix inputs and weights are rounded and clamped to FP16, with accumulation in FP32; native FP32 GEMMs remain FP32. The quality cost against a BF16 reference has not been measured.


## Requests

OpenAI chat, Responses and Anthropic requests with one image and the task prompt; the model card gives the prompts. [Image sources](../configuration/image-sources.md) says which URLs and paths a request may name. Use temperature 0 for OCR.

- **Image size:** one token per 32 x 32 pixels, up to 16,384 tokens (16.7 megapixels); larger images are scaled down, and those under 65,536 pixels up. `max_pixels`, `min_pixels` and `do_resize: false` set it per image or per request ([image size](../running.md#image-size)).
- **Several images:** OvisOCR3 reads each image of a request (tested with 2 and 3). OvisOCR2 returns the text of one of them only, on vLLM too: send it one page per request.

## Scaling

To lose nothing, render pages at the size you want read and send `do_resize: false`. Otherwise the server scales with antialiased bicubic, the filter of the model's own processor. Measured on 96 datasheet pages rendered at 300 DPI and scaled down, F1 of the words and numbers against the PDF's text layer:

| Filter | To 150 DPI | To 100 DPI | To 75 DPI |
| --- | ---: | ---: | ---: |
| Bicubic, antialiased (the server's) | 0.876 | 0.861 | 0.806 |
| Lanczos | 0.875 | 0.863 | 0.812 |
| Area average | 0.875 | 0.863 | 0.810 |
| Bilinear, antialiased | 0.867 | 0.863 | 0.790 |
| Bicubic in linear light | 0.875 | 0.862 | 0.813 |
| Bicubic, not antialiased (OpenCV's `INTER_CUBIC`) | 0.874 | 0.860 | 0.728 |

Only the last one at 75 DPI differs from the server's filter by more than the pages' spread (95% interval). A client that scales for itself should antialias; OpenCV's `INTER_CUBIC` and `INTER_LINEAR` do not. The resolution matters more than the filter.

## Speed and accuracy

These are historical measurements on Lapilli v0.18 with the separate serving changes, not on this branch. OvisOCR3 ran on one V100-SXM2-16GB at a 195 W power limit. Lapilli used Q8_0 weights with `--kv fp16 --max-context 16384 --spec 0 --max-running 16`; 1Cat-vLLM used the BF16 checkpoint converted to FP16. All figures are pages per second. The 150 DPI batch figures are a matched comparison of one run per engine, separate from the runs behind the other figures. For those other figures Lapilli used one run and 1Cat-vLLM the median of three. Single-page rates use 10 pages and exclude client gaps; batch rates use 16 concurrent requests, with 256 pages at 150 DPI and 32 at 300 DPI.

| Engine | 150 DPI single | 150 DPI batch | 300 DPI single | 300 DPI batch |
| --- | ---: | ---: | ---: | ---: |
| Lapilli Q8_0 | 0.369 | 1.597 | 0.225 | 0.467 |
| 1Cat-vLLM | 0.245 | 1.614 | 0.156 | 0.369 |

Mean per-page recall and precision of words and numbers against the PDF text layer differed by at most 0.002 between the engines. This does not measure scans, handwriting or formulas. The runs were sequential by engine, not interleaved.
