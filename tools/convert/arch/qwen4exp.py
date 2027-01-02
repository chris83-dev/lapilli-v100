"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}
# (Lapilli) the projections the engine multiplies where `gguf` holds them (NativeDense::projection_name), and the types a V100 does it
# in (native_mmvq_supported). One in another type is written as Q8_0 when tools/ggufq.py reads that type back, and refused otherwise.
# test_convert_qwen4exp_rows.py holds the three lists to the engine's source and to what ggufq.py reads.
PROJECTIONS = ("attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_shexp", "ffn_up_shexp",
               "ffn_down_shexp", "ffn_gate", "ffn_up", "ffn_down")
PROJECTION = re.compile(r"blk\.\d+\.(" + "|".join(PROJECTIONS) + r")\.weight")
SERVED_ROWS = frozenset({"Q4_0", "Q5_0", "Q5_1", "Q8_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
                         "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "Q2_0"})
READABLE_ROWS = frozenset({"BF16", "F16", "F32", "Q2_K", "Q4_1", "IQ1_S"})


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the vision encoder reads the projector's matrices as BF16/F32, llama.cpp writes them as F16 (pack_vision)
    vision_projector_types = True
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def unserved(self, name, tensor):
        return PROJECTION.fullmatch(name) is not None and tensor.type_name not in SERVED_ROWS

    def rows_q8(self, name, tensor):
        return self.unserved(name, tensor) and tensor.type_name in READABLE_ROWS and \
            len(tensor.shape) == 2 and tensor.shape[0] % 32 == 0

    def check_tensors(self, tensors, kv=None):
        """(Lapilli) A projection nothing can be made of: the engine would load the whole pack, then stop there. A GGUF of a family
        without rules of its own is converted with these ones, and is left alone: its engine may read such rows elsewhere."""
        from model_sections import ConvertError
        lost = {n: t.type_name for n, t in tensors.items() if self.unserved(n, t) and t.type_name not in READABLE_ROWS}
        if lost and (kv or {}).get("general.architecture") == self.name:
            name, kind = next(iter(lost.items()))
            more = f" (and {len(lost) - 1} more projections: {', '.join(sorted(set(lost.values())))})" if len(lost) > 1 else ""
            raise ConvertError(f"{name} is {kind}{more}: a V100 has no kernel for a projection in that type, and this converter cannot "
                               "read it back to write it as Q8_0. Take a GGUF of this model in another type, Q8_0 or Q4_K_M for example")

    def split_source(self, model, kv):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes.
        A GGUF that carries the model's next-n (MTP) layers as its last blocks has them left out first (drop_nextn)."""
        kv = self.drop_nextn(model, kv)
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    @staticmethod
    def drop_nextn(model, kv):
        """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
        blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
        drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
        and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
        nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
        Returns the metadata as the rest of the conversion reads it."""
        k, n = int(kv.get("qwen4exp.nextn_predict_layers", 0) or 0), int(kv.get("qwen4exp.block_count", 0) or 0)
        from model_sections import ConvertError
        markers = {int(m[1]) for name in model.where if (m := re.match(r"blk\.(\d+)\.nextn\.", name))}
        for block in sorted(markers):
            if not n - k <= block < n:
                raise ConvertError(f"blk.{block} has next-n tensors outside the {k} declared draft blocks of {n}")
        if k <= 0:
            return kv
        if k >= n:
            raise ConvertError(f"qwen4exp.nextn_predict_layers {k} leaves no main layer of block_count {n}")
        drop = set(range(n - k, n))
        layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
        for L in sorted(drop):
            if L not in markers:
                raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
        gone = [name for name in model.where if layer(name) in drop]
        for name in gone:
            del model.where[name]

        def trimmed(md):
            out = {}
            for key, v in md.items():
                if key == "qwen4exp.nextn_predict_layers":
                    continue
                if key == "qwen4exp.block_count":
                    v = n - k
                # PLE arrays index heads, n-gram positions or selected layers, never the block table.
                elif (key.startswith("qwen4exp.") and not key.startswith("qwen4exp.ple.")
                      and isinstance(v, list) and len(v) == n):
                    v = v[:n - k]
                out[key] = v
            return out
        # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
        for g in getattr(model, "files", ()):
            new = trimmed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
              f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
        return trimmed(kv)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        stem = gguf_stem(first_gguf)
        for model in ("Qwen4-35B-A3B", "Flash-Next"):
            if tag := re.search(re.escape(model) + r"[-.](.+)$", stem, re.I):
                return f"{'Qwen3.8-' if model == 'Flash-Next' else ''}{model} {tag.group(1)}"
        return "Qwen4-35B-A3B" if self.is_35b(kv) or "qwen4-35b" in stem.lower() else "Qwen3.8-Flash-Next"

    @staticmethod
    def is_35b(kv) -> bool:
        return kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH

    def official_packs(self, kv) -> str:
        """The repository of the packs Basalt's author publishes for this model."""
        return "jesdga/Qwen4-35B-A3B-Basalt" if self.is_35b(kv) else "jesdga/Qwen3.8-Flash-Next-Basalt"


register(Qwen4Exp())
