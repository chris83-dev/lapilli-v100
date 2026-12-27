"""Synthetic pack tests for convert.py --mtp-from."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from test_experts_graft import HEADER_BYTES, ModelFile, as_version_2, compact, run_tool, sha, write_pack
from experts_graft import copy_with
from model_file import resplit


class MtpGraft(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base.basalt"
        self.donor = self.root / "donor.basalt"
        self.out = self.root / "out.basalt"
        self.partial = self.root / "out.basalt.partial"
        self.ck = {"experts": {"repack": "GPTQ"}, "sections_from": {"copied": ["experts"]}}
        self.sections = {"tokenizer/" + n: b"{}" for n in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json")}
        self.sections.update({"experts": b"target", "experts.layout": b"layout", "mtp/dense.index": b"index",
                              "mtp/dense": b"old", "mtp/experts": b"OLD", "mtp/draft_vocab": b"keep",
                              "meta": compact({"checkpoint": self.ck})})
        write_pack(self.base, list(self.sections.items()))
        self.changes = {"mtp/dense": b"new", "mtp/experts": b"NEW"}
        self.other = self.sections | self.changes | {"experts": b"another", "mtp/draft_vocab": b"x",
                                                    "meta": compact({"checkpoint": {}})}
        write_pack(self.donor, list(self.other.items()))
        self.pieces = self.root / "pieces"
        self.pieces.mkdir()
        with self.donor.open("rb") as f:
            self.header = f.read(HEADER_BYTES)
        (self.pieces / "header.bin").write_bytes(self.header)
        for name, data in self.changes.items():
            (self.pieces / (name.replace("/", "-") + ".bin")).write_bytes(data)

    def graft(self, donor):
        return copy_with(donor, self.base, self.out, False, mtp=True)

    def test_pack_and_pieces(self):
        before = sha(self.base), sha(self.donor)
        digest = self.graft(self.donor)
        self.assertEqual(sha(self.out), digest)
        m = ModelFile(str(self.out))
        for name, data in (self.sections | self.changes).items():
            self.assertTrue(m.verify(name))
            if name != "meta":
                self.assertEqual(m.read(name), data)
        record = {"size": self.donor.stat().st_size, "header_sha256": hashlib.sha256(self.header).hexdigest(),
                  "copied": list(self.changes)}
        self.assertEqual(json.loads(m.read("meta"))["checkpoint"], self.ck | {"mtp_from": record})
        second = self.root / "second.basalt"
        run_tool("convert.py", "--sections-from", self.base, "--mtp-from", self.pieces, "--out", second)
        self.assertEqual(sha(second), digest)
        self.assertEqual(before, (sha(self.base), sha(self.donor)))

    def test_version_2(self):
        as_version_2(self.base)
        self.graft(self.pieces)
        self.assertEqual(self.out.read_bytes()[8:12], (2).to_bytes(4, "little"))

    def split_pack(self, path):
        directory = self.root / "split"
        directory.mkdir()
        parts = [Path(p) for p in resplit(str(path), str(directory), 3 << 20)]
        self.assertGreater(len(parts), 1)
        self.assertEqual(ModelFile(str(parts[0])).version, 3)
        return parts

    def test_multipart_donor_matches_pieces(self):
        parts = self.split_pack(self.donor)
        donor = ModelFile(str(parts[0]))
        with parts[0].open("rb") as f:
            header = f.read(HEADER_BYTES)
        (self.pieces / "header.bin").write_bytes(header)
        for name in self.changes:
            self.assertGreater(donor.part_of[name], 0)
        self.graft(parts[0])
        result = ModelFile(str(self.out))
        self.assertEqual(result.version, 2)
        for name, payload in self.changes.items():
            self.assertEqual(result.read(name), payload)
        self.assertEqual(result.read("mtp/draft_vocab"), b"keep")
        record = json.loads(result.read("meta"))["checkpoint"]["mtp_from"]
        self.assertEqual(record["size"], sum(p.stat().st_size for p in parts))
        self.assertEqual(record["header_sha256"], hashlib.sha256(header).hexdigest())
        second = self.root / "pieces.basalt"
        copy_with(self.pieces, self.base, second, False, mtp=True)
        self.assertEqual(sha(second), sha(self.out))

    def test_multipart_input_cannot_be_overwritten(self):
        parts = self.split_pack(self.donor)
        donor = ModelFile(str(parts[0]))
        target = parts[donor.part_of["mtp/experts"]]
        before = sha(target)
        with self.assertRaisesRegex(SystemExit, "is a file it reads"):
            copy_with(parts[0], self.base, target, True, mtp=True)
        self.assertEqual(sha(target), before)

    def test_multipart_base_refused(self):
        parts = self.split_pack(self.base)
        with self.assertRaisesRegex(SystemExit, "join it first"):
            copy_with(self.donor, parts[0], self.out, False, mtp=True)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.partial.exists())

    def test_conflicting_modes(self):
        text = run_tool("convert.py", "--sections-from", self.base, "--mtp-from", self.donor,
                        "--experts-from", self.donor, "--out", self.out, fails=True)
        self.assertIn("--mtp-from takes", text)
        self.assertFalse(self.out.exists())

    def test_incompatible(self):
        for name in ("mtp/dense.index", "experts.layout", "tokenizer/vocab.json", "mtp/experts"):
            with self.subTest(name=name):
                bad = self.root / (name.replace("/", "-") + ".basalt")
                write_pack(bad, list((self.other | {name: b"!"}).items()))
                with self.assertRaisesRegex(SystemExit, name):
                    self.graft(bad)
                self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            self.graft(self.base)

    def test_corruption_preserves_destination(self):
        self.out.write_bytes(b"keep")
        (self.pieces / "mtp-experts.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(SystemExit, "digest mismatch"):
            copy_with(self.pieces, self.base, self.out, True, mtp=True)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertFalse(self.partial.exists())

    def test_existing_partial_and_inputs(self):
        self.partial.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.graft(self.pieces)
        self.assertEqual(self.partial.read_bytes(), b"keep")
        self.partial.unlink()
        for path in (self.base, self.donor):
            with self.assertRaises(SystemExit):
                copy_with(self.donor, self.base, path, True, mtp=True)
