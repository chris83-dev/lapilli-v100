"""Give a pack the experts of a newer pack of the same model (Lapilli).

    python3 tools/convert/experts_graft.py --experts-from NEWER --base BASE.basalt --out MODEL.basalt [--force]
    python3 tools/convert/convert.py --sections-from BASE.basalt --experts-from NEWER --out MODEL.basalt [--force]

NEWER is the newer .basalt pack, or a directory holding three pieces of it (what About > Models downloads, about half of
the file): header.bin, its first 64 KiB; experts.section and meta.section, those two sections byte for byte. Its `experts`
section must be the size of BASE's and its `experts.layout` the same, to the bit: the engine then reads it as it reads
BASE's. Qwen4-35B-A3B: the pack its packer published on 5 December 2026 (jesdga/Qwen4-35B-A3B-Basalt, revision
1b3070221a) holds NVFP4 experts calibrated with GPTQ, in the layout of the first pack's (revisions c0bba5d2 and 48ac2749),
whose other sections this fork reads; the newer pack's own int8 dense and head and FP8 hyper-connections it does not.

MODEL is BASE with NEWER's `experts`. Every other byte is BASE's (its header, each section in its place, the zeros between
them) but for the header's file size, its `experts` and `meta` entries, and the `meta` section, BASE's last: BASE's meta with
`checkpoint.experts` taken from NEWER's (how those experts were made, word for word) and `checkpoint.sections_from` naming
NEWER (its size and the SHA-256 of its header, which holds each of its sections' SHA-256). The file is the same whether NEWER
is the pack or its pieces. Checked before anything is written: both headers, BASE's layout, the experts' size and layout,
NEWER's meta against its header; while the file is written, each section against the header it comes from (BASE's, or
NEWER's for the experts). MODEL is written as MODEL.partial and renamed when whole; the SHA-256 of the whole file, computed
as it is written, is printed at the end. It reads and writes 64 MiB at a time.

Both packs are read as model_file.ModelFile reads them (NEWER's pieces in the same layout), .basalt versions 2 and 3.
NEWER may come in parts: the pack is then its first file, NAME-01.basalt, whose first 64 KiB is header.bin, and its size
is every part's. BASE is one file, as MODEL is (tools/resplit.py joins a pack of parts, and cuts one). MODEL keeps BASE's
version, and its header is the one model_file.build_header writes for BASE's table with the new `experts` and `meta`
entries; BASE's own header is first checked to be build_header's for its own table, so that every byte of it is kept but
those.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from model_file import (COPY_CHUNK, ENTRY, HEADER, HEADER_BYTES, LEGACY_VERSION, MAGIC, PART, SECTION_ALIGN,  # noqa: E402
                        VERSION, ModelFile, build_header)

PIECES = ("header.bin", "experts.section", "meta.section")


def die(msg: str) -> None:
    raise SystemExit("convert: " + msg)


class Header:
    """A pack's 64 KiB header, versions 2 and 3 (model_file.py's layout): its version, the size of the whole pack (every
    part's), and each section's offset in its part's file, size and SHA-256, in the table's order."""

    def __init__(self, raw: bytes, what: str):
        if len(raw) < HEADER_BYTES:
            die(f"{what}: {len(raw)} bytes, not a whole header")
        magic, version, n, file_bytes, part, extra, _, _ = HEADER.unpack_from(raw, 0)
        if magic != MAGIC:
            die(f"{what}: not a .basalt model file")
        if version not in (LEGACY_VERSION, VERSION):
            die(f"{what}: .basalt version {version}, this tool reads versions {LEGACY_VERSION} and {VERSION}")
        if part != 0 or (version == LEGACY_VERSION and extra):
            die(f"{what}: not the header of a pack's first file")
        if not 0 < n or HEADER.size + n * ENTRY.size + extra * PART.size > HEADER_BYTES:
            die(f"{what}: {n} sections")
        self.raw, self.version, self.what = bytes(raw[:HEADER_BYTES]), version, what
        later = (PART.unpack_from(raw, HEADER.size + n * ENTRY.size + i * PART.size)[0] for i in range(extra))
        self.total = file_bytes + sum(later)
        self.sections: dict[str, tuple[int, int, bytes]] = {}
        for i in range(n):
            name, off, size, digest, pt, _ = ENTRY.unpack_from(raw, HEADER.size + i * ENTRY.size)
            name = name.rstrip(b"\0").decode("utf-8")
            if name in self.sections:
                die(f"{what}: two sections named {name}")
            if pt > extra:
                die(f"{what}: its {name} section is in a part the pack does not have")
            self.sections[name] = (off, size, digest)

    def get(self, name: str) -> tuple[int, int, bytes]:
        if name not in self.sections:
            die(f"{self.what}: no {name} section")
        return self.sections[name]


def open_pack(path: Path, one_file: bool) -> tuple[Header, ModelFile]:
    """The pack at `path` (one file, or the first of its parts unless `one_file`), every file of it the size its header
    gives."""
    try:
        m = ModelFile(str(path), one_file=one_file)
    except (ValueError, OSError) as e:
        die(str(e))
    for p, size in zip(m.parts, m.part_bytes):
        if os.path.getsize(p) != size:
            die(f"{p}: {os.path.getsize(p)} bytes, its header says {size}")
    with path.open("rb") as f:
        return Header(f.read(HEADER_BYTES), str(path)), m


class Newer:
    """NEWER: a whole pack, or the directory of its three pieces."""

    def __init__(self, path: Path):
        if path.is_dir():
            missing = [p for p in PIECES if not (path / p).is_file()]
            if missing:
                die(f"{path}: no " + ", ".join(missing))
            raw = (path / "header.bin").read_bytes()
            if len(raw) != HEADER_BYTES:
                die(f"{path / 'header.bin'}: {len(raw)} bytes, a header is {HEADER_BYTES}")
            self.header = Header(raw, str(path / "header.bin"))
            self.experts_file, self.experts_at = path / "experts.section", 0
            size = self.header.get("experts")[1]
            if self.experts_file.stat().st_size != size:
                die(f"{self.experts_file}: {self.experts_file.stat().st_size} bytes, its header says {size}")
            self.meta = (path / "meta.section").read_bytes()
            self.files = [path / p for p in PIECES]
        elif path.is_file():
            self.header, m = open_pack(path, one_file=False)
            self.header.get("experts")   # refused by name here, not by a KeyError of ModelFile.at
            self.header.get("meta")
            where, self.experts_at, _ = m.at("experts")
            self.experts_file = Path(where)
            self.meta = m.read("meta")
            self.files = [Path(p) for p in m.parts]
        else:
            die(f"missing input: {path}")
        _, size, digest = self.header.get("meta")
        if len(self.meta) != size or hashlib.sha256(self.meta).digest() != digest:
            die(f"{path}: its meta is not the one its header names")
        try:
            meta = json.loads(self.meta)
        except ValueError:
            die(f"{path}: its meta is not JSON")
        experts = meta.get("checkpoint", {}).get("experts") if isinstance(meta, dict) and isinstance(meta.get("checkpoint"), dict) else None
        if not isinstance(experts, dict):
            die(f"{path}: its meta does not say how its experts were made (checkpoint.experts)")
        self.experts_record = experts


def _copy(src, dst, n: int, sums) -> None:
    """n bytes from src's position to dst, every hash of `sums` fed with them."""
    left = n
    while left:
        b = src.read(min(COPY_CHUNK, left))
        if not b:
            raise OSError(f"{src.name}: short read")
        dst.write(b)
        for h in sums:
            h.update(b)
        left -= len(b)


MTP_FILES = {"mtp/dense": "mtp-dense.bin", "mtp/experts": "mtp-experts.bin"}


class MtpSource:
    """Read only the two drafter payloads. Compatibility checks use the donor directory's digests."""

    def __init__(self, path: Path, base: Header):
        self.sources = {}
        if path.is_dir():
            header = path / "header.bin"
            if not header.is_file() or header.stat().st_size != HEADER_BYTES:
                die(f"{header}: expected a complete {HEADER_BYTES}-byte header")
            self.header = Header(header.read_bytes(), str(header))
            self.files = [header]
            for name, filename in MTP_FILES.items():
                piece = path / filename
                if not piece.is_file() or piece.stat().st_size != self.header.get(name)[1]:
                    die(f"{piece}: missing or wrong size")
                self.sources[name] = (piece, 0)
                self.files.append(piece)
        else:
            self.header, pack = open_pack(path, one_file=False)
            self.files = [Path(p) for p in pack.parts]
            for name in MTP_FILES:
                self.header.get(name)
                where, offset, _ = pack.at(name)
                self.sources[name] = (Path(where), offset)

        if not base.get("mtp/draft_vocab")[1]:
            die(f"{base.what}: empty draft vocabulary")
        tokenizers = {n for n in base.sections if n.startswith("tokenizer/")}
        if tokenizers != {n for n in self.header.sections if n.startswith("tokenizer/")}:
            die("different tokenizer sections")
        for name in sorted(tokenizers | {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer.json",
                                         "tokenizer/token_type.json", "experts.layout", "mtp/dense.index"}):
            if not base.get(name)[1] or base.get(name)[1:] != self.header.get(name)[1:]:
                die(f"{name}: incompatible MTP donor")
        for name in MTP_FILES:
            if not base.get(name)[1] or base.get(name)[1] != self.header.get(name)[1]:
                die(f"{name}: incompatible size")
        if all(base.get(n)[2] == self.header.get(n)[2] for n in MTP_FILES):
            die(f"{base.what} already holds this drafter")


def copy_with(newer_path: Path, base: Path, out: Path, force: bool, *, mtp: bool = False) -> str:
    """Copy the base with replacement sections and record the donor in checkpoint metadata."""
    if not base.is_file():
        die(f"missing input: {base}")
    b, _ = open_pack(base, one_file=True)
    newer = MtpSource(newer_path, b) if mtp else Newer(newer_path)
    if mtp and out.is_symlink():
        die(f"{out} is a symbolic link")
    if out.exists():
        if out.samefile(base) or any(out.samefile(p) for p in newer.files if p.exists()):
            die(f"{out} is a file it reads")
        if not force:
            die(f"{out} exists; use --force to overwrite")
    if mtp:
        sources = newer.sources
    else:
        sources = {"experts": (newer.experts_file, newer.experts_at)}
        _, e_size, e_digest = b.get("experts")
        _, n_size, n_digest = newer.header.get("experts")
        if n_size != e_size:
            die(f"experts: {e_size} bytes in {base}, {n_size} in {newer_path}: not the same model")
        if b.get("experts.layout")[2] != newer.header.get("experts.layout")[2]:
            die(f"experts.layout: {base} and {newer_path} lay their experts out differently")
        if n_digest == e_digest:
            die(f"{base} already holds these experts")
    order = sorted(b.sections.items(), key=lambda kv: kv[1][0])
    end = HEADER_BYTES
    for name, (off, size, _) in order:
        if off % SECTION_ALIGN or off < end:
            die(f"{base}: its {name} section at byte {off} is not where a pack's next section starts")
        end = off + size
    m_off, m_size, m_digest = b.get("meta")
    if order[-1][0] != "meta" or end != b.total:
        die(f"{base}: meta is not its last section, or the file goes on past it")
    table = [(name, 0, off, size, digest) for name, (off, size, digest) in b.sections.items()]
    if build_header(0, 0, b"\0" * 32, b.total, table, version=b.version) != b.raw:
        die(f"{base}: its header holds bytes model_file.build_header does not write, which this tool would not keep")

    with base.open("rb") as f:
        f.seek(m_off)
        raw = f.read(m_size)
    if hashlib.sha256(raw).digest() != m_digest:
        die(f"{base}: its meta is not the one its header names")
    meta = json.loads(raw)
    ck = meta.get("checkpoint") if isinstance(meta, dict) else None
    if not isinstance(ck, dict):
        die(f"{base}: its meta has no checkpoint record")
    if mtp:
        if ck.get("mtp_from") is not None:
            die(f"{base}: it already records checkpoint.mtp_from")
        record = "mtp_from"
    else:
        if ck.get("sections_from") is not None:
            die(f"{base}: it already holds sections of another pack (checkpoint.sections_from)")
        ck["experts"] = newer.experts_record
        record = "sections_from"
    ck[record] = {"size": newer.header.total, "header_sha256": hashlib.sha256(newer.header.raw).hexdigest(),
                  "copied": list(sources)}
    new_meta = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    total = m_off + len(new_meta)
    new = {name: newer.header.get(name)[1:] for name in sources}
    new["meta"] = (len(new_meta), hashlib.sha256(new_meta).digest())
    head = build_header(0, 0, b"\0" * 32, total,
                        [(name, pt, off) + new.get(name, (size, digest)) for name, pt, off, size, digest in table], version=b.version)

    part = out.with_name(out.name + ".partial")
    whole = hashlib.sha256()
    created = False
    try:
        with base.open("rb") as fb, part.open("xb") as w:
            created = True
            w.write(head)
            whole.update(head)
            pos = HEADER_BYTES
            for name, (off, size, digest) in order:
                fb.seek(pos)
                gap = fb.read(off - pos)
                if gap.strip(b"\0"):
                    die(f"{base}: bytes that are not zeros before its {name} section")
                w.write(gap)
                whole.update(gap)
                h = hashlib.sha256()
                if name in sources:
                    source, offset = sources[name]
                    with source.open("rb") as fe:
                        fe.seek(offset)
                        _copy(fe, w, size, (h, whole))
                    if h.digest() != new[name][1]:
                        if name == "experts":
                            die(f"{newer_path}: its experts are not the ones its header names")
                        die(f"{newer_path}: {name} digest mismatch")
                    print(f"{name}: {size} bytes from {newer_path}, SHA-256 {h.hexdigest()} as its header says", flush=True)
                elif name == "meta":
                    w.write(new_meta)
                    whole.update(new_meta)
                else:
                    fb.seek(off)
                    _copy(fb, w, size, (h, whole))
                    if h.digest() != digest:
                        die(f"{base}: its {name} section is not the one its header names")
                pos = off + size
            w.flush()
            os.fsync(w.fileno())
        if part.stat().st_size != total:
            die(f"{part}: {part.stat().st_size} bytes written, {total} expected")
        if force or not mtp:
            os.replace(part, out)
        else:
            os.link(part, out)
            part.unlink()
    except BaseException:
        if created:
            part.unlink(missing_ok=True)
        raise
    sha = whole.hexdigest()
    print(f"done: {out} is {total} bytes, SHA-256 {sha}", flush=True)
    return sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experts-from", metavar="NEWER", required=True,
                    help="the newer pack (its first file if it comes in parts), or a directory of its pieces: header.bin, "
                         "experts.section, meta.section")
    ap.add_argument("--base", metavar="BASE.basalt", required=True, help="the pack whose experts are replaced (one file)")
    ap.add_argument("--out", metavar="MODEL.basalt", required=True)
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()
    copy_with(Path(a.experts_from), Path(a.base), Path(a.out), a.force)


if __name__ == "__main__":
    main()
