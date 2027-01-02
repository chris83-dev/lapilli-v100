import contextlib
import io
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pack_vision  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from pack_vision import vision_sections, vocab_only_gguf  # noqa: E402


def s(x: bytes) -> bytes:
    return struct.pack("<Q", len(x)) + x


def kv(key, vtype, payload):
    return s(key.encode()) + struct.pack("<I", vtype) + payload


def gguf(entries, tensors=b"", n_tensors=0):
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, len(entries)) + b"".join(entries) + tensors


def tensor_info(name=b"w"):
    return s(name) + struct.pack("<IQ", 1, 4) + struct.pack("<IQ", 0, 0) + b"\0" * 64


ENTRIES = [kv("general.architecture", 8, s(b"qwen")), kv("split.count", 4, struct.pack("<I", 3)),
           kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + s(b"a") + s(b"bb")),
           kv("x.f", 9, struct.pack("<IQ", 6, 2) + b"\0" * 8)]


class Pack(unittest.TestCase):
    def test_sections(self):
        with tempfile.TemporaryDirectory() as d:
            mm, shard = os.path.join(d, "mm.gguf"), os.path.join(d, "s1.gguf")
            with open(mm, "wb") as f:
                f.write(b"M" * 10)
            with open(shard, "wb") as f:
                f.write(gguf(ENTRIES, b"T" * 100, n_tensors=1))
            (n1, b1, p1, o1, z1), (n2, b2, p2, o2, z2) = vision_sections(mm, [shard])
            self.assertEqual((n1, b1, p1, o1, z1), ("vision/mmproj", None, mm, 0, 10))
            self.assertEqual((n2, p2, o2, z2), ("vision/text_vocab", None, 0, len(b2)))
            self.assertEqual(b2[:4], b"GGUF")
            self.assertEqual(struct.unpack_from("<IQQ", b2, 4), (3, 0, 3))
            self.assertNotIn(b"split.count", b2)
            self.assertIn(b"tokenizer.ggml.tokens", b2)
            self.assertEqual(len(b2) % 32, 0)

    def test_no_tokenizer(self):
        with tempfile.TemporaryDirectory() as d:
            mm, shard = os.path.join(d, "mm.gguf"), os.path.join(d, "s1.gguf")
            with open(mm, "wb") as f:
                f.write(b"M")
            with open(shard, "wb") as f:
                f.write(gguf(ENTRIES[:1]))
            with self.assertRaises(ValueError):
                vision_sections(mm, [shard])

    def _assert_roundtrip(self, entries, initial_read):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.gguf"
            out = Path(d) / "vocab.gguf"
            src.write_bytes(gguf(entries, tensor_info(), n_tensors=1))
            expected = {k: v for k, v in GGUFFile(src).metadata.items() if not k.startswith("split.")}
            with mock.patch.object(pack_vision, "_INITIAL_READ", initial_read):
                data = vocab_only_gguf(str(src))
            self.assertIsNotNone(data)
            self.assertEqual(len(data) % 32, 0)
            out.write_bytes(data)
            parsed = GGUFFile(out)
            self.assertEqual(parsed.tensors, [])
            self.assertEqual(parsed.metadata, expected)

    def test_chunk_boundary_crossing_last_entry(self):
        base = ENTRIES[:3]
        scores = [float(i) * 0.25 for i in range(64)]
        fixed_array = kv("tokenizer.ggml.scores", 9, struct.pack(f"<IQ{len(scores)}f", 6, len(scores), *scores))
        long_string = kv("tokenizer.chat_template", 8, s(b"{% for m in messages %}" * 12))
        merges = [f"tok{i} tok{i + 1}".encode() for i in range(20)]
        string_array = kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, len(merges)) + b"".join(s(m) for m in merges))
        fixed_scalar = kv("general.quantization_version", 10, struct.pack("<Q", 0x0102030405060708))

        cases = [
            ("fixed_array", base + [fixed_array], len(gguf(base + [fixed_array])) - 100),
            ("string", base + [long_string], len(gguf(base + [long_string])) - 50),
            ("string_array_last_elem", base + [string_array], len(gguf(base + [string_array])) - 5),
            ("fixed_scalar", base + [fixed_scalar], len(gguf(base + [fixed_scalar])) - 3),
            ("key_mid_name", base + [fixed_scalar], len(gguf(base)) + 16),
            ("multi_growth", base + [fixed_array, long_string, string_array], 32),
        ]
        for label, entries, initial_read in cases:
            with self.subTest(label=label, initial_read=initial_read):
                self._assert_roundtrip(entries, initial_read)

    def test_truncated_file_raises(self):
        base = ENTRIES[:3]
        fixed_array = kv("tokenizer.ggml.scores", 9, struct.pack("<IQ4f", 6, 4, 1.0, 2.0, 3.0, 4.0))
        long_string = kv("tokenizer.chat_template", 8, s(b"template-payload"))
        string_array = kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 2) + s(b"a b") + s(b"c defg"))
        fixed_scalar = kv("general.quantization_version", 10, struct.pack("<Q", 42))

        cases = [
            ("fixed_array", gguf(base + [fixed_array])[:-4]),
            ("string", gguf(base + [long_string])[:-5]),
            ("string_array", gguf(base + [string_array])[:-3]),
            ("fixed_scalar", gguf(base + [fixed_scalar])[:-3]),
            ("key", gguf(base + [fixed_scalar])[:len(gguf(base)) + 12]),
            ("header", b"GGUF" + struct.pack("<I", 3)),
        ]
        with tempfile.TemporaryDirectory() as d:
            for label, payload in cases:
                for exact_chunk in (False, True):
                    with self.subTest(label=label, exact_chunk=exact_chunk):
                        p = Path(d) / f"{label}_{exact_chunk}.gguf"
                        p.write_bytes(payload)
                        initial_read = len(payload) if exact_chunk else pack_vision._INITIAL_READ
                        with mock.patch.object(pack_vision, "_INITIAL_READ", initial_read):
                            with self.assertRaises(struct.error):
                                vocab_only_gguf(str(p))


def _projector(path, tensors, projector="qwen4vl", file_type=None):
    """A projector GGUF: `tensors` is [(name, shape, type_name, raw bytes)]."""
    from gguf_writer import GGUFWriter
    w = GGUFWriter()
    w.add("general.architecture", "clip", "string")
    if projector:
        w.add("clip.projector_type", projector, "string")
    if file_type is not None:
        w.add("general.file_type", file_type, "u32")
    for name, shape, type_name, data in tensors:
        w.add_raw(name, shape, type_name, data)
    w.write(path)


def f16_projector(path, projector, matrices, vectors=()):
    """(Lapilli) A projector as llama.cpp's F16 files are: `matrices` in F16, `vectors` in F32. Returns the values of each."""
    import numpy as np
    rng = np.random.default_rng(7)
    values = {n: rng.standard_normal(12).astype("<f2") for n in matrices} | {n: rng.standard_normal(3).astype("<f4") for n in vectors}
    _projector(path, [(n, [4, 3] if n in matrices else [3], "F16" if n in matrices else "F32", v.tobytes()) for n, v in values.items()],
               projector, file_type=1)
    return {n: v.astype(np.float32) for n, v in values.items()}


def check_projector(test, data, values, bf16):
    """(Lapilli) `data`, a pack's projector, holds `values`: the tensors `bf16` rounded to BF16 as ggml does, the others exact in F32."""
    import ggufq
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "held.gguf"
        path.write_bytes(data)
        g = GGUFFile(path)
    test.assertEqual({t.name: t.type_name for t in g.tensors}, {n: "BF16" if n in bf16 else "F32" for n in values})
    for t in g.tensors:
        at, v = g.data_start + t.offset, values[t.name]
        want = ggufq.quantize(v, ggufq.GGMLQuantizationType.BF16) if t.name in bf16 else v
        test.assertEqual(data[at:at + t.expected_bytes()], want.tobytes(), t.name)
        test.assertEqual(t.shape, [4, 3] if np.size(v) == 12 else [3], t.name)


def asked(path, function=""):
    """(Lapilli) {tensor: type} of what an encoder's loader asks a projector for, read from its source (block tensors as block 3)."""
    text = re.sub(r"//[^\n]*", "", (Path(__file__).resolve().parents[2] / path).read_text(encoding="utf-8"))
    if function:
        text = re.search(r"^(inline )?bool " + re.escape(function) + r"\(.*?^\}", text, re.S | re.M)[0]
    out = {}
    for call, before, name in re.findall(r'\b(f32|b16|bf)\(([^;"]*)"([^"]+)"', text):
        block = "v.blk.3." if re.search(r"\bp \+", before) else ""
        for part in ("attn_q", "attn_k", "attn_v") if "qkv[i]" in before else ("",):
            out[block + part + name] = "F32" if call == "f32" else "BF16"
    return out | {name: {"0": "F32", "30": "BF16"}[ty] for name, ty in re.findall(r'\bneed\("([^"]+)", (\d+),', text)}


class ProjectorTypes(unittest.TestCase):
    def test_the_types_are_those_each_encoder_asks_for(self):      # (Lapilli)
        stage, cpu = "src/vision/encoder_stage.cuh", "src/vision/encoder_cpu.cpp"
        shared = [asked(stage, "CudaEncoder::Impl::stage"), asked(cpu, "CpuEncoder::init")]
        qwen = [{n: ty for n, ty in t.items() if n != "mm.pre_norm.weight"} for t in shared]      # Hy4's branch of the same functions
        merge = asked("src/vision/hy4_weights.hpp")
        self.assertEqual(merge, {"mm.0.weight": "F32", "mm.2.weight": "F32"})
        for projector, towers, some in (
                ("qwen3vl_merger", qwen, {"mm.2.weight", "v.blk.3.attn_qkv.weight"}),      # Qwen4's
                ("hy_v4_flash", [t | merge for t in shared], {"mm.2.weight", "v.blk.3.attn_k.weight"}),
                ("inkling2v", [asked(stage, "CudaEncoder::Impl::stage_cls"), asked(cpu, "CpuEncoder::init_cls")], {"v.blk.3.attn_v.weight"}),
                ("gemma4v", [asked(stage, "CudaEncoder::Impl::stage_pool")], {"mm.input_projection.weight", "v.blk.3.ffn_gate.weight"}),
                ("deepseek41v", [asked("src/models/deepseek41/vision/encoder.cu")], {"mm.1.weight", "v.blk.3.ffn_gate.weight"})):
            for tower in towers:
                self.assertLessEqual(some | {"v.patch_embd.weight", "v.blk.3.ln1.weight", "v.blk.3.ffn_down.weight"}, tower.keys(), projector)
                self.assertEqual({n: pack_vision.projector_target_type(n, projector) for n in tower}, tower, projector)

    def test_a_cut_projector_is_refused_not_rewritten(self):      # (Lapilli) rewritten, it would look whole
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "mmproj-F16.gguf"
            f16_projector(src, "deepseek41v", ["mm.1.weight", "mm.2.weight"])
            whole, out = src.read_bytes(), io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertIsNotNone(pack_vision.rewritten_projector(src))
                self.assertEqual(out.getvalue(), "note: the F16 tensors of mmproj-F16.gguf are written as BF16 and F32, "
                                                 "the types the image encoder reads\n")
                src.write_bytes(whole[:-16])      # the last tensor's 24 bytes, then 8 of padding
                with self.assertRaisesRegex(SystemExit, r"^convert: .*mmproj-F16.gguf: the file ends before the data of mm.2.weight"):
                    pack_vision.rewritten_projector(src)
                src.write_bytes(whole[:60])       # a cut header: left to the engine, which says what it is
                self.assertIsNone(pack_vision.rewritten_projector(src))

    def test_target_types(self):
        t = pack_vision.projector_target_type
        self.assertEqual(t("mm.0.weight", "qwen4vl"), "BF16")
        self.assertEqual(t("mm.1.weight", "qwen4vl"), "BF16")
        self.assertEqual(t("mm.2.weight", "qwen4vl"), "BF16")
        self.assertEqual(t("mm.0.weight", "hy_v4_flash"), "F32")
        self.assertEqual(t("v.blk.7.attn_qkv.weight", "qwen4vl"), "BF16")
        self.assertEqual(t("v.blk.7.ffn_down.weight", "qwen4vl"), "BF16")
        self.assertEqual(t("v.blk.7.ln1.weight", "qwen4vl"), "F32")
        self.assertEqual(t("v.patch_embd.weight.1", "qwen4vl"), "F32")
        self.assertEqual(t("v.position_embd.weight", "qwen4vl"), "F32")

    def _rewrite(self, tensors, projector="qwen4vl", file_type=None):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "mm.gguf"
            _projector(src, tensors, projector, file_type)
            self.assertTrue(pack_vision.projector_needs_fix(src))
            out = Path(d) / "out.gguf"
            out.write_bytes(pack_vision.rewrite_projector_types(src))
            got = {t.name: (t.type_name, t.shape) for t in GGUFFile(out).tensors}
            self.assertEqual(GGUFFile(out).metadata["clip.projector_type"], projector)
            return got, out.read_bytes(), GGUFFile(out).metadata

    def test_the_file_type_stops_claiming_f16(self):
        # unsloth's mmproj-BF16.gguf declares 32 (MOSTLY_BF16); a rewritten F16 projector must not keep saying 1
        import numpy as np
        _, _, meta = self._rewrite([("mm.0.weight", [4, 2], "F16", np.zeros(8, dtype=np.float16).tobytes())],
                                   file_type=1)
        self.assertEqual(meta["general.file_type"], 32)

    def test_f16_becomes_the_read_types(self):
        import numpy as np
        f16 = lambda n: np.arange(n, dtype=np.float16).tobytes()
        got, _, _ = self._rewrite([
            ("mm.0.weight", [4, 2], "F16", f16(8)),
            ("mm.2.weight", [4, 2], "F16", f16(8)),
            ("v.blk.3.attn_qkv.weight", [2, 3], "F16", f16(6)),
            ("v.blk.3.ln1.weight", [2], "F16", f16(2)),
            # the two patch kernels are the F32 outliers among the matrices, and the ones that used to reach the
            # engine as F16: a regression here is silent until an image is sent
            ("v.patch_embd.weight", [2, 3], "F16", f16(6)),
            ("v.patch_embd.weight.1", [2, 3], "F16", f16(6)),
            ("v.patch_embd.bias", [2], "F32", np.zeros(2, dtype="<f4").tobytes()),
        ])
        self.assertEqual(got["mm.0.weight"], ("BF16", [4, 2]))
        self.assertEqual(got["mm.2.weight"], ("BF16", [4, 2]))
        self.assertEqual(got["v.blk.3.attn_qkv.weight"], ("BF16", [2, 3]))
        self.assertEqual(got["v.blk.3.ln1.weight"], ("F32", [2]))
        self.assertEqual(got["v.patch_embd.weight"], ("F32", [2, 3]))
        self.assertEqual(got["v.patch_embd.weight.1"], ("F32", [2, 3]))
        self.assertEqual(got["v.patch_embd.bias"], ("F32", [2]))

    def test_an_already_correct_projector_is_not_rewritten(self):
        import numpy as np
        # unsloth also publishes mmproj-BF16.gguf, whose 334 tensor types already match the encoder: no F16, no
        # rewrite, and the pack keeps that file's bytes exactly
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "mm.gguf"
            _projector(src, [("mm.0.weight", [4, 2], "BF16", np.zeros(8, dtype="<u2").tobytes()),
                             ("v.patch_embd.weight", [2, 3], "F32", np.zeros(6, dtype="<f4").tobytes())])
            self.assertFalse(pack_vision.projector_needs_fix(src))

    def test_hy4_merge_products_stay_f32(self):
        import numpy as np
        got, _, _ = self._rewrite([("mm.0.weight", [4, 2], "F16", np.zeros(8, dtype=np.float16).tobytes())],
                               projector="hy_v4_flash")
        self.assertEqual(got["mm.0.weight"], ("F32", [4, 2]))

    def test_only_f16_is_touched(self):
        import numpy as np
        # a projector already in the read types is not rewritten at all
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "mm.gguf"
            _projector(src, [("mm.0.weight", [4, 2], "BF16", np.zeros(8, dtype="<u2").tobytes())])
            self.assertFalse(pack_vision.projector_needs_fix(src))

    def test_f16_rounds_to_nearest_even(self):
        import numpy as np
        # 1.0 stays 1.0; exactly halfway goes to the even mantissa (0x3F80); past halfway rounds up
        src = np.array([1.0, 1.0 + 2 ** -8, 1.0 + 2 ** -8 + 2 ** -10], dtype=np.float16).tobytes()
        out = np.frombuffer(pack_vision._f16_to(src, "BF16"), dtype="<u2")
        self.assertEqual(out[0], 0x3F80)
        self.assertEqual(out[1], 0x3F80)                      # a tie, and 0x3F80 has the even mantissa
        self.assertEqual(out[2], 0x3F81)                      # past the midpoint


if __name__ == "__main__":
    unittest.main()
