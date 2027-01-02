"""(Lapilli) The chat models About > Models can download: the packs this fork measured on V100s, each from Hugging Face at
a fixed revision, checked by its size and its SHA-256. Written by the study's fabriquer_catalogue.py from Hugging Face's own
listing (every size and hash copied by the program, never by hand). Nothing else is ever downloaded: a request names a model
of this list, never an address.

* A model Basalt publishes as a ready pack ("source") is that one file. The others ("build") are made here by
  tools/convert/convert.py from their published files, with the very command that made the pack measured; the pack built
  must be the one this converter makes, byte for byte (its SHA-256), else it is removed. For DaisyRose and Tinfield it is
  the pack measured. The DeepSeek Coder's measured pack was made before upstream's b5984918 (#740), which writes the same
  meta in another key order (the engine reads it by name): its SHA-256 here is the pack this converter makes, the measured
  one with that meta. The Qwen4 with GPTQ experts was measured made from our own conversion of the model, whose sections
  are the Qwen4-35B-A3B pack's but for the experts it replaces, the vision tower's model name and the meta: its SHA-256
  here is the pack made from the published one. The Qwen4 with DFlash 2 was measured made from Basalt's first upload of the
  Qwen4-35B-A3B pack (c0bba5d2), whose meta named another license (the same tensors): its SHA-256 here is the pack made from
  the pack of this list, the same bytes on two builds. The Qwen4 GPTQ 1207 is the GPTQ pack with a newer drafter: its SHA-256
  here is the pack its "lighter" recipe made from that one; its "build" gives the same file.
* A "copy" step copies the pack of another model as it is, for a step that adds to a pack (--into).
* A source with an "offset" is its "size" bytes from there in the published file (a section of a newer pack, as its
  header places it; "header.bin" is that header), downloaded and checked as a file of its own.
* "lighter": a second recipe for the same pack, byte for byte, taken in place of "build" when this server has every pack it
  uses (in its model folder, or where its config names it): the Qwen4 with the drafter of 7 December is made from the GPTQ
  pack of v0.12 to v0.18 with 0.3 GB, where "build" downloads up to 63 GB. Its "description" is the one the page then shows.
* "replaced_by": a newer model of this list takes its place. Its pack is still served to who has it, under the same name and
  with the same settings; the page no longer offers it to the others.
* CONVERTER: the converter those SHA-256 were proven with (the files the release ships as tools/convert). A test fails
  when it changes: the built packs are then proven again with the new one.
* In "args": {src:DIR} is the folder of the sources of that "dir" (a checkpoint's folder name goes into the pack's meta:
  the name the measured pack was built from), {src:DIR/NAME} one of them, {pack} the pack being made,
  {pack:MODEL} the installed pack of another model of this list ("uses": installed first when it is missing), {undo} a new
  folder for what the step could undo.
* "settings": the measured command line as a config entry (the v0.7 session of seven models); "needs": the cards and the
  RAM it was measured with (a 96 GB machine shows about 90 GiB)."""

HF = "https://huggingface.co/{repo}/resolve/{rev}/{path}"


def _parts(repo: str, rev: str, path: str, folder: str, *parts: tuple) -> list[dict]:
    """Sources that are pieces of one published file: (name, offset, size, SHA-256) each."""
    return [{"repo": repo, "rev": rev, "path": path, "offset": at, "size": size, "sha256": sha, "dir": folder, "name": name}
            for name, at, size, sha in parts]


# the Qwen4's experts calibrated by GPTQ, in Basalt's newer pack, and its MTP drafter of 7 December 2026 (docs/mtp-graft.md)
GPTQ_PARTS = _parts("jesdga/Qwen4-35B-A3B-Basalt", "1b3070221a6b6d8fd40a591049c0db298378ed5f", "Qwen4-35B-A3B-NVFP4.basalt", "gptq",
                    ("header.bin", 0, 65536, "4ffad913b47912b3024d30b567c68ef08c6d8516d1058ffcca1966517d2ea211"),
                    ("experts.section", 155189248, 18119557120, "eaab0e0a62f349fff69c8d7d283d9cd6f5ce75240a0b07ada3fc34b3bb9e3130"),
                    ("meta.section", 34372321280, 11945199, "d166f6874408747ae07e3894e50acef3ae0863987f7fbd31ea328365c98fa92c"))
MTP1207_PARTS = _parts("ezboarderz/Qwen4-35B-A3B-NVFP4-Basalt", "7dc76952e351fffafeb586392cbef14e0c8afa17",
                       "NVIDIA-Qwen4-35B-A3B-NVFP4-mtp1207.basalt", "mtp1207",
                       ("header.bin", 0, 65536, "1eac856920d66eb6d7aba13d832d10d8c4e4030546dcb762b4f977f63cf2fce7"),
                       ("mtp-dense.bin", 44103106560, 69106688, "5c081e3d658b60df8e83ace9aefa2c83dda746a35bb485d2d1b881edfe662e7e"),
                       ("mtp-experts.bin", 44174409728, 226492416, "6b8dae3e347b57abb63917562ae4262d826c4974b9879c8612ea9075f3728c8b"))

# id (the name the API reports) -> the model
MODELS = {
    "qwen3.8-27b": {
        "label": "Qwen3.8-27B",
        "description": "A dense model of 27 billion parameters, with thinking and tools; its drafter writes several tokens at a time.",
        "pack": {
            "name": "Qwen3.8-27B-QUASAR-NVFP4.basalt",
            "size": 21149505930,
            "sha256": "5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba"
        },
        "source": {
            "repo": "jesdga/Qwen3.8-27B-Basalt",
            "rev": "10c9a90e0bf9e0809c37ae439c735647b835b74e",
            "path": "Qwen3.8-27B-QUASAR-NVFP4.basalt",
            "size": 21149505930,
            "sha256": "5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba"
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0",
            "kv": "int8"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "qwen3.6-35b-a3b": {
        "label": "Qwen3.6-35B-A3B",
        "description": "A mixture of experts: 35 billion parameters, 3 billion active, with thinking and tools, image input; its drafter writes several tokens at a time.",
        "pack": {
            "name": "Qwen3.6-35B-A3B-NVFP4.basalt",
            "size": 22642604981,
            "sha256": "57fca1e920fce077e917c5a9d3b9e9f7052a2d94c627d67a8c26ef6472bbd536"
        },
        "source": {
            "repo": "jesdga/Qwen3.6-35B-A3B-Basalt",
            "rev": "8ff4fb88119f0206ffe041d8da178a95c7c3d085",
            "path": "Qwen3.6-35B-A3B-NVFP4.basalt",
            "size": 22642604981,
            "sha256": "57fca1e920fce077e917c5a9d3b9e9f7052a2d94c627d67a8c26ef6472bbd536"
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "qwen4-35b-a3b": {
        "label": "Qwen4-35B-A3B",
        "description": "Qwen's mixture of experts: 35 billion parameters, 3 billion active, with thinking and tools, image input; its drafter writes several tokens at a time. The pack as Basalt publishes it.",
        "pack": {
            "name": "Qwen4-35B-A3B-NVFP4.basalt",
            "size": 45373384493,
            "sha256": "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625"
        },
        "source": {
            "repo": "jesdga/Qwen4-35B-A3B-Basalt",
            "rev": "48ac27498ea36dbcc56db55fe96eba6b4b05626a",
            "path": "Qwen4-35B-A3B-NVFP4.basalt",
            "size": 45373384493,
            "sha256": "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625"
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "qwen4-35b-a3b-gptq": {
        "label": "Qwen4-35B-A3B, GPTQ",
        "description": "The same model with its experts calibrated by GPTQ: answers closer to the full-precision model's (21% less divergence, measured here), at the same speed. Qwen4-35B-A3B, GPTQ 1207 is made from this pack, with a newer drafter.",
        "pack": {
            "name": "Qwen4-35B-A3B-NVFP4-GPTQ.basalt",
            "size": 45373384990,
            "sha256": "d3709314569209c85d5669ab25610d458bc24dbefc298766f91070587c50bc6a"
        },
        "build": {
            "sources": GPTQ_PARTS,
            "uses": [
                "qwen4-35b-a3b"
            ],
            "steps": [
                {
                    "what": "pack",
                    "args": [
                        "--sections-from",
                        "{pack:qwen4-35b-a3b}",
                        "--experts-from",
                        "{src:gptq}",
                        "--out",
                        "{pack}"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0"
        },
        "licenses": [
            "apache-2.0"
        ],
        "replaced_by": "qwen4-35b-a3b-gptq-1207"
    },
    "qwen4-35b-a3b-gptq-1207": {
        "label": "Qwen4-35B-A3B, GPTQ 1207",
        "description": "The same model with its experts calibrated by GPTQ: answers closer to the full-precision model's (21% less divergence, measured here). Its drafter is the newer one Qwen published on 7 December. Built here from the Qwen4-35B-A3B pack and about 18 GB of two newer packs.",
        "pack": {
            "name": "Qwen4-35B-A3B-NVFP4-GPTQ-1207.basalt",
            "size": 45373385163,
            "sha256": "0b6e2b414976e4aa69846aba5a9c5356d103f9d14ec59a2e498bcff5818fca02"
        },
        "build": {
            "sources": [*GPTQ_PARTS, *MTP1207_PARTS],
            "uses": ["qwen4-35b-a3b"],
            "steps": [{"what": "pack", "args": ["--sections-from", "{pack:qwen4-35b-a3b}", "--experts-from", "{src:gptq}",
                                                "--mtp-from", "{src:mtp1207}", "--out", "{pack}"]}]
        },
        "lighter": {
            "description": "The GPTQ pack you have, with the newer drafter Qwen published on 7 December: the same answers, only how fast it writes changes. Built here from that pack: about 0.3 GB to download.",
            "sources": MTP1207_PARTS,
            "uses": ["qwen4-35b-a3b-gptq"],
            "steps": [{"what": "pack", "args": ["--sections-from", "{pack:qwen4-35b-a3b-gptq}", "--mtp-from", "{src:mtp1207}",
                                                "--out", "{pack}"]}]
        },
        "needs": {"gpus": 1, "ram_gib": 0},
        "settings": {"gpu": "0"},
        "licenses": ["apache-2.0"]
    },
    "qwen4-35b-a3b-dflash2": {
        "label": "Qwen4-35B-A3B, DFlash 2",
        "description": "The same model with RadixArk's block drafter, which it starts with: JSON is written much faster than with its own drafter, prose a little slower (measured on a V100). Made here from the Qwen4-35B-A3B pack, which stays the one advised.",
        "pack": {
            "name": "Qwen4-35B-A3B-NVFP4-DF2.basalt",
            "size": 45937527267,
            "sha256": "0ce02827e41671f82e07cba829ab01f54c921016b60e912c934644d140fd6c02"
        },
        "build": {
            "sources": [
                {
                    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
                    "rev": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                    "path": "README.md",
                    "size": 3950,
                    "sha256": "326c15966794cc99291f2d9236fdd29912b8cea5ef6c1b1098c8bac00447ce13",
                    "dir": "dflash2"
                },
                {
                    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
                    "rev": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                    "path": "config.json",
                    "size": 2072,
                    "sha256": "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
                    "dir": "dflash2"
                },
                {
                    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
                    "rev": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                    "path": "model.safetensors",
                    "size": 790326352,
                    "sha256": "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
                    "dir": "dflash2"
                },
                {
                    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
                    "rev": "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                    "path": "LICENSE",
                    "size": 11539,
                    "sha256": "233865af62bb52d7674c43c1478f1744c9022aee9561085296fdfbc7d1b384ea",
                    "dir": "dflash2"
                }
            ],
            "uses": [
                "qwen4-35b-a3b"
            ],
            "steps": [
                {
                    "what": "copy",
                    "args": [
                        "{pack:qwen4-35b-a3b}",
                        "{pack}"
                    ]
                },
                {
                    "what": "drafter",
                    "args": [
                        "--drafter",
                        "{src:dflash2}",
                        "--into",
                        "{pack}",
                        "--undo-dir",
                        "{undo}"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0",
            "drafter": "dflash2"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "inkling-2-mini": {
        "label": "Inkling 2 Mini",
        "description": "Thinking Machines Lab's mixture of experts: 26.2 billion parameters, 3.4 billion active, image input.",
        "pack": {
            "name": "Inkling-2-Mini-NVFP4-DQ8.basalt",
            "size": 19734300551,
            "sha256": "f7b4e5f8e17681c4735a7dfc51ffd8e805c44184fad4e1778b13187d79dc3787"
        },
        "source": {
            "repo": "jesdga/Inkling-2-Mini-Basalt",
            "rev": "3d27b47c40f290ecfbf3ae70265bddb65c2635c1",
            "path": "Inkling-2-Mini-NVFP4-DQ8.basalt",
            "size": 19734300551,
            "sha256": "f7b4e5f8e17681c4735a7dfc51ffd8e805c44184fad4e1778b13187d79dc3787"
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0",
            "kv": "fp16",
            "vram-reserve-mib": 700
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "inkling-2-mini-dflash2": {
        "label": "Inkling 2 Mini, DFlash 2",
        "description": "The same model with incoai's block drafter, which writes faster than its own on most texts; made here from the Inkling 2 Mini pack.",
        "pack": {
            "name": "Inkling-2-Mini-NVFP4-DQ8-DF2.basalt",
            "size": 20367652805,
            "sha256": "7c3b6e5ab742555e6b5c4b2fb704156e83750c8809057978e5787953dd3ce1c4"
        },
        "build": {
            "sources": [
                {
                    "repo": "incoai/Inkling-2-Mini-DFlash2",
                    "rev": "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
                    "path": "README.md",
                    "size": 4660,
                    "sha256": "e809da60c54b754707657585ef479981925cfc9a14d3d4fe5223189b354a8a91",
                    "dir": "dflash2"
                },
                {
                    "repo": "incoai/Inkling-2-Mini-DFlash2",
                    "rev": "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
                    "path": "config.json",
                    "size": 1311,
                    "sha256": "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa",
                    "dir": "dflash2"
                },
                {
                    "repo": "incoai/Inkling-2-Mini-DFlash2",
                    "rev": "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
                    "path": "model.safetensors",
                    "size": 989975616,
                    "sha256": "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
                    "dir": "dflash2"
                }
            ],
            "uses": [
                "inkling-2-mini"
            ],
            "steps": [
                {
                    "what": "pack",
                    "args": [
                        "--sections-from",
                        "{pack:inkling-2-mini}",
                        "--dflash2",
                        "{src:dflash2}",
                        "--out",
                        "{pack}",
                        "--workers",
                        "8"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0",
            "kv": "fp16",
            "vram-reserve-mib": 700
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "gemma-4-26b-a4b": {
        "label": "Gemma 4 26B A4B",
        "description": "Google's mixture of experts: 26 billion parameters, 4 billion active, image input.",
        "pack": {
            "name": "Gemma-4-26B-A4B-it-NVFP4-F8.basalt",
            "size": 18425226881,
            "sha256": "47b5c5a4fcabee663544a4a6b1f7551bfe780b4925b02b6f1cd0ff5ae8e2db9d"
        },
        "source": {
            "repo": "jesdga/Gemma-4-Basalt",
            "rev": "aec7c37c4ed2c0066d56d8597aa064f0114c81e6",
            "path": "Gemma-4-26B-A4B-it-NVFP4-F8.basalt",
            "size": 18425226881,
            "sha256": "47b5c5a4fcabee663544a4a6b1f7551bfe780b4925b02b6f1cd0ff5ae8e2db9d"
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "daisyrose-27b": {
        "label": "DaisyRose-27B",
        "description": "RadixArk's fine-tune of the 27B for agent tasks, built here from its NVFP4 checkpoint with the 27B's drafter.",
        "pack": {
            "name": "DaisyRose-27B-NVFP4.basalt",
            "size": 23749973433,
            "sha256": "27103e958844ecafc1f10ce0ecb501a69e09ee901128649cb240d09d300b6cf4"
        },
        "build": {
            "sources": [
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "LICENSE",
                    "size": 11544,
                    "sha256": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "README.md",
                    "size": 14629,
                    "sha256": "99982116042911f05dde0cd181285b062fddd5dd11d9bc4764bd4993b4b03404",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "chat_template.jinja",
                    "size": 8952,
                    "sha256": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "config.json",
                    "size": 81834,
                    "sha256": "36f53bd9dad0963c2800c934f920998357f467f3e6795f7d03146faf221ee865",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "generation_config.json",
                    "size": 214,
                    "sha256": "d0d6dc40794a570ed9a66a005146ea5dc537ce11c42eb00c676bd220f6c01cf2",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "hf_quant_config.json",
                    "size": 52968,
                    "sha256": "f599595eb5dde0eb7204a6abc7454161fbc472b234437c8a3f45813f33c712e2",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "merges.txt",
                    "size": 3353259,
                    "sha256": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00001-of-00006.safetensors",
                    "size": 3033102744,
                    "sha256": "ce75a78ba1c49ee849ac043e8744b2adbe23968c66e36d8682947763318e5cdc",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00002-of-00006.safetensors",
                    "size": 3965729704,
                    "sha256": "cb46114c3c5ce503b211874c1d91037e65c875907b3d4d37c4ec7f293f2015a7",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00003-of-00006.safetensors",
                    "size": 3972501312,
                    "sha256": "67a01bde0b6e5e59e7580060f0c7557c217ae1602eca0d363bf24fa71688890c",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00004-of-00006.safetensors",
                    "size": 3951782744,
                    "sha256": "8e4f0c3e643e0c9ea9ee13b03a34ddb805322ff49fbeb10778005ec5cc406c86",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00005-of-00006.safetensors",
                    "size": 3972511736,
                    "sha256": "47aaf5edfe09df796656afad5a88459900a5f4a6d59769f3497d70af57fab7c1",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model-00006-of-00006.safetensors",
                    "size": 3026080344,
                    "sha256": "1d25ec9530b97641a62b0a0ce68f1fa7f96b4998cb4a35d2d2464bcd0ca3b4ec",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "model.safetensors.index.json",
                    "size": 214866,
                    "sha256": "7833ddbee2e0f15a340d5c318aeeabdd42d1fc4f33dff91c1e3477382eec8999",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "preprocessor_config.json",
                    "size": 390,
                    "sha256": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "tokenizer.json",
                    "size": 12809320,
                    "sha256": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "tokenizer_config.json",
                    "size": 17928,
                    "sha256": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "video_preprocessor_config.json",
                    "size": 385,
                    "sha256": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
                    "dir": "nvfp4"
                },
                {
                    "repo": "RadixArk/DaisyRose-27B-NVFP4",
                    "rev": "d7a485994f1cc0c756efb9f157a9842b2df703fc",
                    "path": "vocab.json",
                    "size": 6722759,
                    "sha256": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
                    "dir": "nvfp4"
                },
                {
                    "repo": "z-lab/Qwen3.8-27B-DFlash2",
                    "rev": "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
                    "path": "README.md",
                    "size": 5397,
                    "sha256": "0c06405ffff835f4da26115114a6dd7bb4a8b8a6881c17edd3a1086a99281269",
                    "dir": "dflash2"
                },
                {
                    "repo": "z-lab/Qwen3.8-27B-DFlash2",
                    "rev": "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
                    "path": "config.json",
                    "size": 1239,
                    "sha256": "873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980",
                    "dir": "dflash2"
                },
                {
                    "repo": "z-lab/Qwen3.8-27B-DFlash2",
                    "rev": "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
                    "path": "model.safetensors",
                    "size": 3848817896,
                    "sha256": "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c",
                    "dir": "dflash2"
                }
            ],
            "steps": [
                {
                    "what": "pack",
                    "args": [
                        "--checkpoint",
                        "{src:nvfp4}",
                        "--drafter",
                        "{src:dflash2}",
                        "--out",
                        "{pack}",
                        "--name",
                        "DaisyRose-27B NVFP4",
                        "--workers",
                        "8"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 1,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0",
            "kv": "int8"
        },
        "licenses": [
            "apache-2.0"
        ]
    },
    "mistral-5-nano": {
        "label": "Mistral 5 Nano",
        "description": "Mistral's mixture of experts: 95 billion parameters, 7 billion active, with thinking and tools, image input.",
        "pack": {
            "name": "Mistral-5-Nano-Preview-MXFP4.basalt",
            "size": 59214119810,
            "sha256": "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"
        },
        "source": {
            "repo": "jesdga/Mistral-5-Nano-Basalt",
            "rev": "3a5683425369909fd2b9cb48fb8793567c6e156b",
            "path": "Mistral-5-Nano-Preview-MXFP4.basalt",
            "size": 59214119810,
            "sha256": "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"
        },
        "needs": {
            "gpus": 2,
            "ram_gib": 0
        },
        "settings": {
            "gpu": "0,1",
            "kv": "fp8"
        },
        "licenses": [
            "mistral-5"
        ]
    },
    "flash-next": {
        "label": "Qwen3.8-Flash-Next",
        "description": "A mixture of experts: 512 experts in each of its 48 layers, image input; the experts that do not fit on the cards are read from RAM.",
        "pack": {
            "name": "Qwen3.8-FN-UD-Q4_K_XL.basalt",
            "size": 115307561176,
            "sha256": "1e33bd4837ec26f5771509e3f8e2ab911af4562264e6fb8e0993d6711da00c01"
        },
        "source": {
            "repo": "jesdga/Qwen3.8-Flash-Next-Basalt",
            "rev": "fc721830e519ab52012d372e89b90d9a7df30ff2",
            "path": "Qwen3.8-FN-UD-Q4_K_XL.basalt",
            "size": 115307561176,
            "sha256": "1e33bd4837ec26f5771509e3f8e2ab911af4562264e6fb8e0993d6711da00c01"
        },
        "needs": {
            "gpus": 2,
            "ram_gib": 90
        },
        "settings": {
            "gpu": "0,1",
            "kv": "int8",
            "mmap-experts": True,
            "resident-experts": True,
            "peer-exclusive": True,
            "vram-reserve-mib": 700,
            "ram-reserve-mib": 16384
        },
        "licenses": [
            "qwen-community-fn"
        ]
    },
    "tinfield-1": {
        "label": "Tinfield-1",
        "description": "badtheorylabs' fine-tune of the Flash-Next for terminal work, built here from its GGUF files and the Flash-Next pack.",
        "pack": {
            "name": "Tinfield-1-Q4_K_XL.basalt",
            "size": 115250943691,
            "sha256": "58f46e18fd25a9a3346a00a79742311451897f6d935966802ac8c7c3f187da7c"
        },
        "build": {
            "sources": [
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00001-of-00006.gguf",
                    "size": 3364284800,
                    "sha256": "abc73634210c74e999526d5f37d192ebcebf4a9ac883eed501e1d14436a2f746",
                    "dir": "gguf"
                },
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00002-of-00006.gguf",
                    "size": 28800138432,
                    "sha256": "01ea9ac70e5051ab255ad73c3fe270dbd955c01cfeb16b69e3def867fa4a2c0c",
                    "dir": "gguf"
                },
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00003-of-00006.gguf",
                    "size": 24164555328,
                    "sha256": "f5559a6971719745a288c97a6536f64fb4f3661278faf0f17d5421acd07e43a6",
                    "dir": "gguf"
                },
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00004-of-00006.gguf",
                    "size": 23988456000,
                    "sha256": "09d0976ed0086e8e89035adb1af9b553b2daad17d46f12007ddb039ecb2ad964",
                    "dir": "gguf"
                },
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00005-of-00006.gguf",
                    "size": 24646974976,
                    "sha256": "60fe7a97c12fe1376c8e95d18626c1b68abb4f2fe3604c9f9f8517150ed32b75",
                    "dir": "gguf"
                },
                {
                    "repo": "badtheorylabs/Tinfield-1-Q4_K_XL-GGUF",
                    "rev": "ea53c4c66cff9efdd08c96423838d9a221cca53e",
                    "path": "tinfield-1-Q4_K_XL-00006-of-00006.gguf",
                    "size": 6314190752,
                    "sha256": "556986cee220d9dc0dc15acdba75710852e7a8f2d05621e3afc3eba28afe56cc",
                    "dir": "gguf"
                }
            ],
            "uses": [
                "flash-next"
            ],
            "steps": [
                {
                    "what": "pack",
                    "args": [
                        "--gguf",
                        "{src:gguf/tinfield-1-Q4_K_XL-00001-of-00006.gguf}",
                        "--sections-from",
                        "{pack:flash-next}",
                        "--compat-bf16",
                        "--out",
                        "{pack}",
                        "--name",
                        "Tinfield-1 Q4_K_XL"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 2,
            "ram_gib": 90
        },
        "settings": {
            "gpu": "0,1",
            "kv": "int8",
            "mmap-experts": True,
            "resident-experts": True,
            "peer-exclusive": True,
            "vram-reserve-mib": 700,
            "ram-reserve-mib": 16384
        },
        "licenses": [
            "qwen-community-tinfield"
        ]
    },
    "deepseek-coder": {
        "label": "DeepSeek-V4.1-Flash Coder",
        "description": "ISTA-DASLab's version of DeepSeek-V4.1-Flash for code (192 of its 384 experts in each layer), built here from its GGUF files with Unsloth's drafter.",
        "pack": {
            "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt",
            "size": 192059655012,
            "sha256": "d6dd6521bf19756a80f50e5c41dd5d5b0ed0d2a7f7b78d0f31fd8134539d8037"
        },
        "build": {
            "sources": [
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf",
                    "size": 5780704,
                    "sha256": "108e63d27240da2d99846250727a7b282e05a7fdf2448435e81904b9a98d8a4a",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf",
                    "size": 19776064960,
                    "sha256": "75079999eb3a492ad695f3466fd6a068a1cf1920980eac1c7f51406363fadf7a",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf",
                    "size": 19939989696,
                    "sha256": "ea964e525922f36d3b984299c1a5bb8d896f50b9c2942364cd221c37863331f2",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf",
                    "size": 19682533472,
                    "sha256": "2d95806d186597cb0ea32635c92f0b66a9a6afae1a399ff74b13aebaa4ac7a52",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf",
                    "size": 12719198624,
                    "sha256": "3665b48c3bd46330780caf286ee40a087ac11499e5b7df8c943b098d10f426d4",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                    "size": 110595290816,
                    "sha256": "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3",
                    "dir": "gguf",
                    "name": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf"
                },
                {
                    "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "rev": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "path": "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
                    "size": 972208096,
                    "sha256": "0fdc4b7693f287e9665940cf42bd39c546ffe4f0def89c569d7d0e45d60d2df1",
                    "dir": "gguf"
                },
                {
                    "repo": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
                    "rev": "dfcee0ec8d6b874c6663eca0fc55d90ab32534c8",
                    "path": "dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf",
                    "size": 7976914240,
                    "sha256": "6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a",
                    "dir": "drafter"
                }
            ],
            "steps": [
                {
                    "what": "pack",
                    "args": [
                        "--gguf",
                        "{src:gguf/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf}",
                        "--mmproj",
                        "{src:gguf/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf}",
                        "--out",
                        "{pack}"
                    ]
                },
                {
                    "what": "drafter",
                    "args": [
                        "--dspark",
                        "{src:drafter/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf}",
                        "--into",
                        "{pack}",
                        "--undo-dir",
                        "{undo}"
                    ]
                }
            ]
        },
        "needs": {
            "gpus": 2,
            "ram_gib": 90
        },
        "settings": {
            "gpu": "0,1",
            "kv": "fp16",
            "vram-reserve-mib": 700,
            "ram-reserve-mib": 20480
        },
        "licenses": [
            "mit"
        ]
    },
    "hy4-flash": {
        "label": "Hy4-flash",
        "description": "Tencent's mixture of experts: 220 billion parameters, 12 billion active, image input.",
        "pack": {
            "name": "Hy4-flash-NVFP4.basalt",
            "size": 158746168309,
            "sha256": "f719c779ed92235e74c40cbb5b1555d6007cf51c073d43ca8ff4eb7e9b340178"
        },
        "source": {
            "repo": "jesdga/Hy4-flash-Basalt",
            "rev": "598f2ceedba9e1e5821dcb1c83e8530707069928",
            "path": "Hy4-flash-NVFP4.basalt",
            "size": 158746168309,
            "sha256": "f719c779ed92235e74c40cbb5b1555d6007cf51c073d43ca8ff4eb7e9b340178"
        },
        "needs": {
            "gpus": 2,
            "ram_gib": 90
        },
        "settings": {
            "gpu": "0,1",
            "kv": "fp16",
            "vram-reserve-mib": 856,
            "ram-reserve-mib": 10240
        },
        "licenses": [
            "tencent-hy"
        ]
    }
}

LICENSES = {
    'apache-2.0': ('Apache 2.0', 'https://www.apache.org/licenses/LICENSE-2.0'),
    'mit': ('MIT', 'https://opensource.org/license/mit'),
    'qwen-community-fn': ('Qwen Community License 1.0', 'https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/blob/main/LICENSE'),
    'qwen-community-tinfield': ('Qwen Community License 1.0', 'https://huggingface.co/badtheorylabs/Tinfield-1/blob/main/LICENSE'),
    'mistral-5': ('Mistral 5 Ecosystem Open-Weight License', 'https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md'),
    'tencent-hy': ('Tencent Hy License 1.0', 'https://huggingface.co/jesdga/Hy4-flash-Basalt/blob/main/LICENSE'),
}

# the converter the built packs' SHA-256 were proven with (serve/tests/test_models_install.py: converter_fingerprint)
CONVERTER = {
    "sha256": "959a8567c54ee9359732fd2e5b0732c16175bebdeaf6ca28a5e2903ebee53042",
    "files": 67,
    "proven": "DaisyRose, Tinfield, the DeepSeek Coder, Inkling 2 Mini with DFlash 2, Qwen4-35B-A3B GPTQ and Qwen4-35B-A3B with DFlash 2 built by About > Models, byte for byte"
}
