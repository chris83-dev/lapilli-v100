"""(Lapilli) A Qwen4 GGUF with projections in a type a V100 has no kernel for: written as Q8_0 when that type can be read back, refused
before anything is written otherwise. What a V100 multiplies is read from the engine's source, so the lists cannot drift apart.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_rows.py'"""
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import ggufq  # noqa: E402
import gguf_writer  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from arch import qwen4exp as Q  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, TensorInfo  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from test_format_and_perf import _ref_q8_0  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIDTH, ROWS = 256, 3
TOKENS = ["a", "b", "ab"]


def source(path: str) -> str:
    return re.sub(r"//[^\n]*", "", (ROOT / path).read_text(encoding="utf-8"))


class EngineListsTest(unittest.TestCase):
    def test_the_served_types_are_those_the_engine_multiplies_on_a_v100(self):
        code = source("src/kernels/cuda/native_mmvq.cu")
        body = re.search(r"^bool native_mmvq_supported\(int ggml_type\) noexcept \{(.*?)^\}", code, re.S | re.M)[1]
        two = re.fullmatch(r"\s*if \(\(([^()]*)\) && basalt::core::kCudaCC == 70\) return false;\s*return ([^;]*);\s*", body)
        self.assertIsNotNone(two, "native_mmvq_supported is no longer written as two lists of types: read it again")

        def types(text):
            terms = [t.strip() for t in text.split("||")]
            for t in terms:
                self.assertRegex(t, r"^ggml_type == (\d+|kNativeI8Row)$")      # the int8 rows are no type of a GGUF
            return {GGML_TYPES[int(t.split()[-1])] for t in terms if t[-1].isdigit()}
        newer, every = types(two[1]), types(two[2])
        self.assertLessEqual(newer, every)
        self.assertEqual(Q.SERVED_ROWS, every - newer)

    def test_the_projections_are_those_the_engine_reads_in_place(self):
        names = re.search(r"static const char\* suffixes\[\] = \{(.*?)\};", source("src/models/qwen4exp/decode/native_dense.cpp"), re.S)[1]
        self.assertEqual(sorted(Q.PROJECTIONS), sorted(re.findall(r'"\.(\w+)\.weight"', names)))
        for p in Q.PROJECTIONS:
            self.assertTrue(Q.PROJECTION.fullmatch(f"blk.12.{p}.weight"), p)
        for other in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_inp.weight", "blk.1.ple_key.weight", "blk.3.indexer.q_proj.weight",
                      "blk.3.attn_q_norm.weight", "output.weight", "token_embd.weight"):
            self.assertIsNone(Q.PROJECTION.fullmatch(other), other)

    def test_the_readable_types_are_the_others_that_ggufq_reads(self):
        readable = set()
        for name in BLOCK_GEOMETRY.keys() & ggufq.GGMLQuantizationType.__members__.keys():
            values, size = BLOCK_GEOMETRY[name]
            got = ggufq.dequantize(np.zeros(4 * size, np.uint8), ggufq.GGMLQuantizationType[name])
            self.assertEqual(got.size, 4 * values, name)
            readable.add(name)
        self.assertEqual(Q.READABLE_ROWS, readable - Q.SERVED_ROWS)


def q2_k(block: bytes) -> np.ndarray:
    """A Q2_K block by hand: 16 runs of 16 values, each with a 4-bit scale and a 4-bit minimum."""
    d, dmin = np.frombuffer(block[80:84], "<f2").astype(np.float32)
    return np.array([d * (block[i // 16] & 15) * (block[16 + i // 128 * 32 + i % 32] >> (i % 128 // 32 * 2) & 3) -
                     dmin * (block[i // 16] >> 4) for i in range(256)], np.float32)


def q4_1(block: bytes) -> np.ndarray:
    """A Q4_1 block by hand: 32 codes of 4 bits, a scale and a minimum."""
    d, m = np.frombuffer(block[:4], "<f2").astype(np.float32)
    return np.array([d * (block[4 + i % 16] >> (i // 16 * 4) & 15) + m for i in range(32)], np.float32)


def blocks(type_name: str, seed: int) -> bytes:
    """ROWS rows of WIDTH values as `type_name` stores them: random codes, the scales powers of two (every product exact)."""
    values, size = BLOCK_GEOMETRY[type_name]
    b = np.random.default_rng(seed).integers(0, 256, (ROWS * WIDTH // values, size), np.uint8)
    at, scales = {"Q2_K": (80, (2 ** -7, 2 ** -8)), "Q4_1": (0, (2 ** -4, -0.5)), "IQ1_S": (0, (2 ** -6,))}.get(type_name, (0, ()))
    b[:, at:at + 2 * len(scales)] = np.array(scales, "<f2").view(np.uint8)
    if type_name in ("F32", "F16", "BF16"):
        v = np.random.default_rng(seed).standard_normal(ROWS * WIDTH).astype(np.float32)
        return {"F32": v, "F16": v.astype("<f2"), "BF16": (v.view(np.uint32) >> 16).astype("<u2")}[type_name].tobytes()
    return b.tobytes()


class RowsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name)
        files = {"tokenizer.json": b"{}", "vocab.json": json.dumps({t: i for i, t in enumerate(TOKENS)}).encode(), "merges.txt": b"a b\n",
                 "token_type.json": b"[1]", "chat_template.jinja": b"{{ x }}"}

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (d / name).write_bytes(data)
            return sorted(d.iterdir())
        for patch in (mock.patch.object(convert, "export_tokenizer", tokenizer_files),
                      mock.patch.dict(gguf_writer.TYPE_IDS, {name: i for i, name in GGML_TYPES.items()})):
            patch.start()
            self.addCleanup(patch.stop)

    def gguf(self, types: dict, name="m.gguf", arch="qwen4exp", seed=1):
        """A dense model of one block: its projections `types` {short name: type}, and what every pack needs."""
        g = gguf_writer.GGUFWriter()
        g.add("general.architecture", arch)
        for k, v in {"block_count": 1, "ssm.state_size": 8, "ssm.group_count": 1, "ssm.time_step_rank": 2}.items():
            g.add(f"qwen4exp.{k}", v, "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add("tokenizer.chat_template", "{{ x }}")
        g.add_f32("token_embd.weight", np.ones((len(TOKENS), WIDTH), np.float32))
        self.raw = {}
        for i, (short, ty) in enumerate(types.items()):
            rows = 48 if short == "attn_qkv_gate" else ROWS
            values, size = BLOCK_GEOMETRY.get(ty, (32, 32))
            self.raw[short] = (blocks(ty, seed + i) if ty in BLOCK_GEOMETRY else bytes(ROWS * WIDTH)) * (rows // ROWS)
            g.add_raw(f"blk.0.{short}.weight", [WIDTH, rows], ty, self.raw[short])
        return g.write(self.t / name)

    def convert(self, src, out="out.basalt", **kw):
        """What the converter prints; the pack is self.t / out."""
        a = {**dict(gguf=[str(src)], mmproj=None, out=str(self.t / out), mtp_source=None, mtp_dense=None, draft_vocab=None, name="Tiny",
                    compat_bf16=False, no_vision=True, force=True, sections_from=None), **kw}
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            convert.convert(type("A", (), a)())
        return text.getvalue()

    def verify(self, src, pack="out.basalt"):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            ok = verify_pack.verify(str(self.t / pack), str(src), workers=1)
        return ok, text.getvalue()

    TYPES = {"attn_qkv": "Q2_K", "ssm_out": "Q2_K", "attn_gate": "Q4_1", "ffn_gate": "IQ1_S", "ffn_up": "BF16",
             "attn_q": "Q4_K", "ffn_down": "Q3_K"}

    def test_a_projection_that_can_be_read_back_is_written_as_q8_0(self):
        src = self.gguf(self.TYPES)
        said = self.convert(src)
        notes = [line for line in said.splitlines() if "projections" in line]
        self.assertEqual(notes, [
            "note: 1 projections stored as floats (ffn_up) are written as Q8_0: a V100 has no kernel for BF16 rows",
            "note: 1 projections in IQ1_S (ffn_gate) are written as Q8_0, 0.00 GiB more: the engine has no kernel for IQ1_S rows",
            "note: 2 projections in Q2_K (attn_qkv, ssm_out) are written as Q8_0, 0.00 GiB more: the engine has no kernel for Q2_K rows",
            "note: 1 projections in Q4_1 (attn_gate) are written as Q8_0, 0.00 GiB more: the engine has no kernel for Q4_1 rows"])
        m = ModelFile(str(self.t / "out.basalt"))
        meta, gguf = json.loads(m.read("meta")), m.read("gguf")
        rows = {l.split()[0]: l.split() for l in m.read("dense.index").decode().splitlines() if not l.startswith("#")}
        records = {x["name"]: x for x in meta["conversions"]["tensors"]}
        by_hand = {"Q2_K": (q2_k, 84), "Q4_1": (q4_1, 20)}
        for short, ty in self.TYPES.items():
            name, raw = f"blk.0.{short}.weight", self.raw[short]
            e = meta["tensors"][name]
            held = gguf[e["offset"]:e["offset"] + e["bytes"]]
            self.assertEqual((rows[name][2], rows[name][4], e["shape"]), ("0", "0", [WIDTH, ROWS]), "served from gguf")
            if ty in ("Q4_K", "Q3_K"):
                self.assertEqual((e["type"], held), (ty, raw), "a type the engine multiplies stays as it is")
                self.assertNotIn(name, records)
                continue
            if ty in by_hand:
                read, size = by_hand[ty]
                values = np.concatenate([read(raw[i:i + size]) for i in range(0, len(raw), size)])
            elif ty == "BF16":
                values = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
            else:
                values = ggufq.dequantize(np.frombuffer(raw, np.uint8), ggufq.GGMLQuantizationType[ty]).astype(np.float32)
            self.assertGreater(np.unique(values).size, 2, ty)
            self.assertEqual((e["type"], e["type_id"], e["bytes"]), ("Q8_0", 8, ROWS * WIDTH // 32 * 34), name)
            self.assertEqual(held, _ref_q8_0(values), name)
            self.assertEqual((records[name]["src_type"], records[name]["dst_type"]), (ty, "Q8_0"))
            self.assertLess(records[name]["max_abs_err"], np.abs(values).max() / 250)
        ok, said = self.verify(src)
        self.assertTrue(ok)
        self.assertNotIn("keeps projections", said)
        self.assertRegex(said, r"gguf \(Q2_K as Q8_0\) +2 tensors .*\n(.*\n)*.*gguf \(Q3_K\) +1 tensors")
        self.convert(src, out="compat.basalt", compat_bf16=True)        # the option its page gives for such a GGUF
        compat = ModelFile(str(self.t / "compat.basalt"))
        for section in ("gguf", "dense", "dense.index"):
            self.assertEqual(compat.read(section), m.read(section), section)

    def test_the_room_it_takes_is_said(self):
        t = TensorInfo("blk.0.attn_qkv.weight", [2048, 1 << 19], 10, "Q2_K", 0)       # 2^30 values: 0.33 GiB, 1.06 in Q8_0
        note, = S.RowsQ8(None, [(t.name, "m.gguf", 0, t.expected_bytes(), t)]).notes()
        self.assertIn("(attn_qkv) are written as Q8_0, 0.73 GiB more:", note)

    def test_a_dry_run_says_the_sizes_a_build_writes(self):
        src = self.gguf(self.TYPES)
        self.convert(src)
        m = ModelFile(str(self.t / "out.basalt"))
        said = self.convert(src, out="plan.basalt", dry_run=True)
        plan = {x[1]: int(x[2]) for x in re.finditer(r"^ {9}(\S+) +\d+ +(\d+)$", said, re.M)}
        self.assertEqual(plan, {n: m.section(n)[1] for n in m.names()})
        self.assertFalse((self.t / "plan.basalt").exists())

    def test_the_halves_of_a_merged_weight_are_each_written_as_q8_0(self):
        src = self.gguf({"attn_qkv_gate": "Q2_K"})      # 32 rows of attn_qkv, then 16 of attn_gate (the ssm keys)
        self.assertIn("2 projections in Q2_K (attn_gate, attn_qkv) are written as Q8_0", self.convert(src))
        m = ModelFile(str(self.t / "out.basalt"))
        meta, gguf = json.loads(m.read("meta")), m.read("gguf")
        raw = self.raw["attn_qkv_gate"]
        want = _ref_q8_0(np.concatenate([q2_k(raw[i:i + 84]) for i in range(0, len(raw), 84)]))
        for short, lo, hi in (("attn_qkv", 0, 32), ("attn_gate", 32, 48)):
            e = meta["tensors"][f"blk.0.{short}.weight"]
            self.assertEqual(gguf[e["offset"]:e["offset"] + e["bytes"]], want[lo * 272:hi * 272], short)
        self.assertTrue(self.verify(src)[0])

    def test_verify_compares_the_rows_and_their_record_with_the_source(self):
        src = self.gguf(self.TYPES)
        self.convert(src)
        m = ModelFile(str(self.t / "out.basalt"))
        at = json.loads(m.read("meta"))["tensors"]["blk.0.ssm_out.weight"]["offset"] + 40

        def rewritten(name, edit):
            w = ModelWriter(str(self.t / name))
            for n in m.names():
                w.add_bytes(n, edit(n, m.read(n)))
            w.close()
            return name
        flip = lambda n, b: b[:at] + bytes([b[at] ^ 1]) + b[at + 1:] if n == "gguf" else b
        ok, said = self.verify(src, rewritten("flip.basalt", flip))
        self.assertFalse(ok)
        self.assertIn("blk.0.ssm_out.weight: bytes differ from the source", said)
        lie = lambda n, b: b.replace(b'"src_type":"Q4_1"', b'"src_type":"BF16"') if n == "meta" else b
        ok, said = self.verify(src, rewritten("lie.basalt", lie))
        self.assertFalse(ok)
        self.assertIn("blk.0.attn_gate.weight: meta.conversions says it was BF16, the source has Q4_1", said)
        self.assertFalse(self.verify(self.gguf(self.TYPES, "other.gguf", seed=90))[0], "the rows of another model")
        self.assertFalse(self.verify(self.gguf({**self.TYPES, "ssm_out": "Q4_K"}, "served.gguf"))[0], "rows no rule asks for")

    def test_verify_says_it_of_a_pack_made_before(self):
        src = self.gguf({"attn_qkv": "Q2_K", "ffn_up": "MXFP8", "attn_q": "Q4_K"})
        with mock.patch.object(Q.Qwen4Exp, "rows_q8", lambda *a: False), mock.patch.object(Q.Qwen4Exp, "check_tensors", lambda *a: None):
            self.convert(src)
        ok, said = self.verify(src)
        self.assertTrue(ok, "its bytes are the source's")
        self.assertIn("note: this pack keeps projections in MXFP8, Q2_K, which a V100 has no kernel for", said)

    def test_any_other_type_is_refused_before_anything_is_written(self):
        kept, rewritten, refused = set(), set(), set()
        for ty in sorted(set(GGML_TYPES.values())):
            src = self.gguf({"attn_q": "Q8_0", "ssm_out": ty})
            for dry in (True, False):
                with self.subTest(type=ty, dry=dry):
                    try:
                        said = self.convert(src, out=f"{ty}.basalt", dry_run=dry)
                    except SystemExit as e:
                        self.assertIn("blk.0.ssm_out.weight", str(e))
                        if ty in BLOCK_GEOMETRY:
                            self.assertIn(f"blk.0.ssm_out.weight is {ty}: a V100 has no kernel for a projection in that type", str(e))
                        self.assertEqual([p.name for p in self.t.glob(f"{ty}.basalt*")], [])
                        refused.add(ty)
                    else:
                        (rewritten if "written as Q8_0" in said else kept).add(ty)
        self.assertEqual(kept, Q.SERVED_ROWS)
        self.assertEqual(rewritten, Q.READABLE_ROWS)
        self.assertEqual(refused, set(GGML_TYPES.values()) - Q.SERVED_ROWS - Q.READABLE_ROWS)
        self.assertLessEqual({"MXFP4", "MXFP8", "NVFP4"}, refused)

    def test_a_refusal_counts_them_and_ends_the_command(self):
        src = self.gguf({"attn_q": "MXFP4", "attn_k": "MXFP8", "attn_v": "Q2_K", "attn_output": "MXFP8"})
        r = subprocess.run([sys.executable, convert.__file__, "--gguf", str(src), "--no-vision", "--out", str(self.t / "cli.basalt")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("convert: blk.0.attn_q.weight is MXFP4 (and 2 more projections: MXFP4, MXFP8): a V100 has no kernel", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(list(self.t.glob("cli.basalt*")), [])

    def test_a_family_without_rules_of_its_own_is_not_refused(self):
        src = self.gguf({"attn_q": "MXFP8"}, arch="another")
        self.convert(src)
        e = json.loads(ModelFile(str(self.t / "out.basalt")).read("meta"))["tensors"]["blk.0.attn_q.weight"]
        self.assertEqual(e["type"], "MXFP8")
        self.assertNotIn("keeps projections", self.verify(src)[1])


if __name__ == "__main__":
    unittest.main()
