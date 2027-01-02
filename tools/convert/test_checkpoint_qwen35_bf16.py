"""Conversion defaults for dense and MoE BF16 checkpoints."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from test_checkpoint_qwen35 import C, FF, H, HERE, S, Fixture, Pack, Q, needs_regex, write_safetensors
from checkpoint_qwen35moe import MoePlan


def checkpoint(d: Path, moe: bool, edit_tensors=None, edit_config=None, linear=False):
    fx = Fixture(d, ct=True)
    prefix = "model.language_model.layers."
    old, new = prefix + ("0." if linear else "1."), prefix + "0."
    tensors = {k: v for k, v in fx.tens.items() if k.startswith("model.visual.") or k in (
        "model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight")}
    for k, value in fx.tens.items():
        if not k.startswith(old) or k.startswith(old + "mlp.") or Q.QUANT_SIDE.search(k):
            continue
        name = new + k[len(old):]
        if name.endswith("_packed"):
            shape = (value[1][0], value[1][1] * 2)
            tensors[name[:-len("_packed")]] = ("BF16", shape, bytes(np.prod(shape) * 2))
        else:
            tensors[name] = value
    if linear:
        g = new + "linear_attn."
        for name, shape in (
            ("in_proj_qkv.weight", (6144, H)), ("in_proj_z.weight", (2048, H)),
            ("out_proj.weight", (H, 2048)), ("in_proj_a.weight", (16, H)),
            ("in_proj_b.weight", (16, H)), ("A_log", (16,)), ("dt_bias", (16,)),
            ("conv1d.weight", (6144, 1, 4)),
        ):
            tensors[g + name] = ("BF16", shape, bytes(np.prod(shape) * 2))


    def bf(name, shape):
        tensors[new + "mlp." + name] = ("BF16", shape, bytes(np.prod(shape) * 2))

    projections = (("gate_proj.weight", (FF, H)), ("up_proj.weight", (FF, H)), ("down_proj.weight", (H, FF)))
    if moe:
        bf("gate.weight", (2, H))
        bf("shared_expert_gate.weight", (1, H))
        for name, shape in projections:
            bf("shared_expert." + name, shape)
        bf("experts.gate_up_proj", (2, 2 * FF, H))
        bf("experts.down_proj", (2, H, FF))
    else:
        for name, shape in projections:
            bf(name, shape)
    if edit_tensors:
        edit_tensors(tensors)
    write_safetensors(d / "model-00001-of-00001.safetensors", tensors)

    cfg = json.loads((d / "config.json").read_text())
    tc = cfg["text_config"]
    tc.update(num_hidden_layers=1, layer_types=["linear_attention" if linear else "full_attention"], mtp_num_hidden_layers=0)
    if moe:
        cfg["model_type"] = "qwen3_5_moe"
        tc.update(model_type="qwen3_5_moe_text", linear_num_value_heads=32, num_experts=2,
                  num_experts_per_tok=1, moe_intermediate_size=FF, shared_expert_intermediate_size=FF)
    else:
        cfg["model_type"] = "qwen3_5"
    if edit_config:
        edit_config(tc)
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "README.md").write_text("---\nlicense: apache-2.0\nbase_model: Qwen/test-model\n---\n")
    return fx.v["lm_head.weight"]


@needs_regex
class Qwen35Bf16DefaultsTest(unittest.TestCase):
    def convert(self, d, head=None):
        out = d / f"{head or 'default'}.basalt"
        args = [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out), "--workers", "2"]
        if head:
            args += ["--head", head]
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        p = Pack(out, d)
        return p, p.meta["name"]

    def test_moe_bf16_head_defaults_to_fp8(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            head = checkpoint(d, moe=True)
            p, name = self.convert(d)
            self.assertEqual(name, "test-model NVFP4")
            self.assertEqual(p.meta["tensors"]["output.weight"]["type"], "F8_E4M3")
            np.testing.assert_array_equal(p.f32("output.scale"), np.abs(head).max(-1) / np.float32(448))
            self.assertEqual(self.convert(d, "fp8")[0].meta["tensors"]["output.weight"]["type"], "F8_E4M3")
            self.assertEqual(self.convert(d, "nvfp4")[0].meta["tensors"]["output.weight"]["type"], "NVFP4_PLANES")

    def test_dense_bf16_head_defaults_to_q8(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            checkpoint(d, moe=False)
            p, name = self.convert(d)
            self.assertEqual(name, "test-model Q8_0")
            self.assertEqual(p.meta["tensors"]["output.weight"]["type"], "Q8_0")
            self.assertEqual(p.meta["tensors"]["blk.0.attn_q.weight"]["type"], "Q8_0")
            self.assertEqual(self.convert(d, "fp8")[0].meta["tensors"]["output.weight"]["type"], "F8_E4M3")

    def test_tied_embedding_is_used_as_q8_head_without_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            checkpoint(d, moe=False, edit_tensors=lambda t: t.pop("lm_head.weight"),
                       edit_config=lambda c: c.update(tie_word_embeddings=True, mtp_num_hidden_layers=1,
                                                    linear_num_value_heads=16))
            (d / "model-00001-of-00001.safetensors").rename(d / "model.safetensors")
            ck = C.Checkpoint(d, single=True)
            embedding = ck.values("model.language_model.embed_tokens.weight")
            p, _ = self.convert(d)
            self.assertEqual(p.meta["tensors"]["output.weight"]["type"], "Q8_0")
            self.assertEqual(p.raw("output.weight"), S.q8_0(embedding.reshape(-1)))
            self.assertEqual(p.meta["gguf_kv"]["qwen35.ssm.time_step_rank"], 16)
            self.assertEqual(p.meta["mtp"]["layers"], 0)

    def test_dense_16_head_gdn_projection_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            name = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
            # With one value head per key head, GGUF and checkpoint head order coincide.
            z = np.repeat(np.arange(1, 17, dtype=np.float32), 128)[:, None]
            z = np.broadcast_to(z, (2048, H)).copy()
            def change(t):
                t[name] = ("BF16", z.shape, (z.view(np.uint32) >> 16).astype("<u2").tobytes())
            checkpoint(d, moe=False, linear=True, edit_tensors=change,
                       edit_config=lambda c: c.update(linear_num_value_heads=16))
            p, _ = self.convert(d)
            self.assertEqual(p.meta["tensors"]["blk.0.attn_gate.weight"]["shape"], [H, 2048])
            self.assertEqual(p.raw("blk.0.attn_gate.weight"), S.q8_0(z.reshape(-1)))

    def test_tied_embedding_rejects_unsupported_type_and_row_width(self):
        embed = "model.language_model.embed_tokens.weight"
        for dtype, shape in (("F32", (128, H)), ("BF16", (128, H - 1))):
            with self.subTest(dtype=dtype, shape=shape), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                def change(t):
                    del t["lm_head.weight"]
                    t[embed] = (dtype, shape, bytes(np.prod(shape) * (4 if dtype == "F32" else 2)))
                checkpoint(d, moe=False, edit_tensors=change,
                           edit_config=lambda c: c.update(tie_word_embeddings=True))
                with self.assertRaisesRegex(S.ConvertError, "expected BF16|tied head.*cannot be Q8_0"):
                    Q.Plan(C.Checkpoint(d))

    def test_moe_rejects_16_value_heads(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            checkpoint(d, moe=True, edit_config=lambda c: c.update(linear_num_value_heads=16))
            with self.assertRaisesRegex(S.ConvertError, "GDN head geometry"):
                MoePlan(C.Checkpoint(d))


if __name__ == "__main__":
    unittest.main()
