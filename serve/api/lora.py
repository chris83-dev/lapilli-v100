"""(Lapilli) LoRA adapters on the server, with llama.cpp's words.

A model's adapters come from --lora [NAME=]FILE and --lora-scaled [NAME=]FILE:SCALE (numbered from 0 in the order given),
--lora-init-without-apply (loaded at scale 0) and --lora-text-only; --lora-alias NAME=ADAPTER[:SCALE][,...] gives the model
another name that answers with those adapters. A request's mix is llama.cpp's `lora` field, else the mix of the name it
asked for, else the scales set for everyone (POST /lora-adapters), else the start's; an adapter its list leaves out is at 0.
The engine gets the mix as ` lora=n:force,...` on the request's GEN line (src/program/serve/lora_book.hpp)."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePath

from serve.api.lora_size import Size, mib, need_bytes, size_of

# the engine-side key of a request: the resolved mix, [(number, force), ...] as tuples
REQUEST_KEY = "_lora"
# what the request's run checks again before the engine reads the mix (Adapters.recheck): (name asked, ((number, serial), ...))
CHECK_KEY = "_lora_check"
_SERIALS = itertools.count(1)
# the most adapters an engine holds at once (kernels::lora::kAdapters) and mixes in one request (kMixed)
MOST_LOADED = 8
GONE_KEPT = 64       # the names of adapters taken away that a request still gets a 404 for, the last ones
MOST_MIXED = 4
# the forces the engine takes
FORCE_MIN, FORCE_MAX = -10.0, 10.0
# the folder beside the models the API reads adapters from, and nowhere else
FOLDER = "lora"
# an adapter's name: what requests, aliases and /v1/models use
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def places_of(info) -> int | None:
    """What an engine's INFO says of adapters: None when it says nothing (an engine older than adapters), else how many
    its model takes (0: none). A number however it came (the string "0" is true in Python)."""
    if not isinstance(info, dict) or "lora" not in info:
        return None
    try:
        return int(info.get("lora") or 0)
    except (TypeError, ValueError):
        return 0


def cannot_apply(info) -> str | None:
    """Why an engine applies no adapter, in its words; None when it does."""
    places = places_of(info)
    if places is None:
        return "lora: this engine cannot apply adapters"
    if places <= 0:
        return "lora: this model takes no adapters: Lapilli applies them to Gemma 4, Qwen4, Flash-Next and Tinfield-1 for now"
    return None


def _within(path: str, base: str) -> bool:
    """Whether a real path is `base` or inside it."""
    try:
        return os.path.commonpath([path, base]) == base
    except ValueError:                   # (v0.18) Windows: a link to another drive; it kept the model from starting
        return False


class LoraError(ValueError):
    """A refusal with its HTTP status: 400 for the request's fault, 404 for an adapter that is not there, 409 for a
    change that has no room or would break a name in use."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def engine_key(mix) -> str:
    """The engine protocol's ` lora=n:force,...` for a resolved mix (forces of 0 left out), or nothing.  Only the
    handler's tuples are sent: a request body (whose JSON lists are never tuples) cannot carry one of its own."""
    if not mix or not isinstance(mix, (list, tuple)):
        return ""
    items = []
    for item in mix:
        if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], int) and not isinstance(item[0], bool)
                and isinstance(item[1], float) and math.isfinite(item[1])):
            return ""
        if item[1] != 0.0:
            items.append(item)
    if not items:
        return ""
    return " lora=" + ",".join(f"{n}:{f!r}" for n, f in sorted(items))


def key_of(keys: str) -> str:
    """The ` lora=...` word of a GEN line's keys, or nothing (what PMATCH carries)."""
    at = keys.find(" lora=")
    if at < 0:
        return ""
    end = keys.find(" ", at + 1)
    return keys[at:] if end < 0 else keys[at:end]


def checked_force(value, what: str) -> float:
    """A force as the engine takes it: a finite number from -10 to 10; LoraError naming `what` otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not FORCE_MIN <= value <= FORCE_MAX:
        raise LoraError(f"lora: the scale of {what} must be a number from -10 to 10")
    return float(value)


def checked_name(name, what: str) -> str:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise LoraError(f"lora: {what} {name!r} is not a name: letters, digits, '.', '_' and '-', 64 at most")
    return name


def split_name(value: str) -> tuple[str | None, str]:
    """`NAME=FILE` as (NAME, FILE), or (None, FILE): a name holds no path separator."""
    name, eq, rest = value.partition("=")
    if eq and name and "/" not in name and "\\" not in name:
        return name, rest
    return None, value


def default_name(path: str) -> str:
    """A file's name without its extension, a folder's name (a PEFT adapter); either separator, whatever the system."""
    base = re.split(r"[/\\]", path.rstrip("/\\") or path)[-1]
    stem, dot, ext = base.rpartition(".")
    return stem if dot and stem and ext.lower() in ("gguf", "safetensors") else base


def parse_specs(specs) -> list[tuple[str, str, float]]:
    """--lora and --lora-scaled, in the order given ((option, value) pairs), as (name, file, scale); LoraError otherwise."""
    out: list[tuple[str, str, float]] = []
    for option, value in specs or []:
        if not isinstance(value, str) or not value.strip():
            raise LoraError(f"lora: {option} needs a file")
        scale = 1.0
        if option == "--lora-scaled":
            value, colon, s = value.rpartition(":")          # the last colon: a Windows path holds one (C:\x.gguf:0.5)
            try:
                scale = float(s) if colon else float("nan")
            except ValueError:
                scale = float("nan")
            if not colon or not value:
                raise LoraError(f"lora: --lora-scaled takes [NAME=]FILE:SCALE, not {value + colon + s!r}")
            scale = checked_force(scale, value)
        name, path = split_name(value)
        name = checked_name(name if name is not None else default_name(path), "the adapter name")
        if any(n == name for n, _, _ in out):
            raise LoraError(f"lora: two adapters are named {name}: give each its own (NAME=FILE)")
        out.append((name, path, scale))
    if len(out) > MOST_LOADED:
        raise LoraError(f"lora: {len(out)} adapters, the most is {MOST_LOADED}")
    return out


def parse_alias(text) -> tuple[str, dict[str, float]]:
    """--lora-alias NAME=ADAPTER[:SCALE][,...] as (NAME, {adapter: scale}); LoraError otherwise."""
    alias, eq, rest = str(text).partition("=")
    if not eq or not alias.strip() or any(c.isspace() for c in alias) or not rest.strip():
        raise LoraError(f"lora: --lora-alias takes NAME=ADAPTER[:SCALE][,...], not {text!r}")
    mix: dict[str, float] = {}
    for item in rest.split(","):
        name, colon, s = item.strip().partition(":")
        scale = 1.0
        if colon:
            try:
                scale = float(s)
            except ValueError:
                raise LoraError(f"lora: --lora-alias {alias}: {item.strip()!r} is not ADAPTER[:SCALE]") from None
        checked_name(name, f"--lora-alias {alias}: the adapter")
        if name in mix:
            raise LoraError(f"lora: --lora-alias {alias} names {name} twice")
        mix[name] = checked_force(scale, f"{name} in --lora-alias {alias}")
    if sum(1 for v in mix.values() if v != 0.0) > MOST_MIXED:
        raise LoraError(f"lora: --lora-alias {alias}: at most {MOST_MIXED} adapters in one mix")
    return alias, mix


def alias_names_of(a) -> list[str]:
    """The names a model's --lora-alias options give it (unchecked beyond their shape), for the start's name checks."""
    return [parse_alias(t)[0] for t in (getattr(a, "lora_alias", None) or [])]


def start_room(adapters: "Adapters | None", given: str | None, known=None) -> tuple[list[str], list[str]]:
    """The VRAM the adapters of the start take, read from their files (serve/api/lora_size.py): the engine words that keep
    it (--lora-vram-mib, in MiB) and what the start says. The user's number (`given`) is kept when it holds them, else a
    LoraError gives the one they need. Nothing for a model without adapters, nor for an engine without the flag (`known`
    its flags; it then says that it cannot apply adapters when they are placed)."""
    if adapters is None or not adapters.adapters() or (known is not None and "--lora-vram-mib" not in known):
        return [], []
    need = adapters.need_mib()
    lines = [f"lora: the server could not read the size of {n}: the engine says what it is when it places it"
             for n in adapters.unread()]
    if given is not None:
        try:
            have = int(given)
        except ValueError:
            have = 0
        if have < need:
            raise LoraError(f"lora: the adapters of the start need {need} MiB of VRAM, --lora-vram-mib {given} keeps "
                            f"less: give --lora-vram-mib {need} or more")
        return [], lines + [f"{have} MiB of VRAM kept for adapters (--lora-vram-mib), {need} for those of the start"]
    if need == 0:                                       # none read: nothing to keep, the engine says what they are
        return [], lines
    return ["--lora-vram-mib", str(need)], lines + [f"{need} MiB of VRAM kept for the adapters of the start (--lora-vram-mib)"]


@dataclass
class Adapter:
    number: int
    name: str
    path: str
    scale: float                     # the scale for everyone: --lora 1.0, --lora-scaled, 0 with --lora-init-without-apply
    text_only: bool = False
    from_api: bool = False           # loaded by POST /v1/load_lora_adapter: its name is a model name too (vLLM)
    page: bool = False               # (v0.16) kept by the page (Engine settings): left out at a start that refuses it
    rank: int | None = None
    bytes: int | None = None
    fingerprint: str | None = None
    note: str | None = None
    serial: int = field(default_factory=lambda: next(_SERIALS))   # this adapter and no other, whatever its number
    size: Size | None = None         # what it takes on the card, read from its file (serve/api/lora_size.py); None: unread
    size_read: bool = False


def kept_mib(engine) -> int | None:
    """The VRAM an engine keeps for adapters (its --lora-vram-mib, 0 without one); None for an engine the server did not
    start with flags (the scripted engine of the tests): nothing to hold a load against."""
    spawn = getattr(engine, "spawn", None)
    if not isinstance(spawn, tuple) or len(spawn) < 2 or not isinstance(spawn[1], list):
        return None
    words = spawn[1]
    at = max((i for i, w in enumerate(words) if w == "--lora-vram-mib"), default=None)
    try:
        return max(int(words[at + 1]), 0) if at is not None and at + 1 < len(words) else 0
    except ValueError:
        return 0


class Adapters:
    """One model's adapters and the names they give it. Thread-safe: requests read it while the routes change it."""

    def __init__(self, specs: list[tuple[str, str, float]], aliases: dict[str, dict[str, float]] | None = None,
                 init_without_apply: bool = False, text_only: bool = False, folder: Path | None = None):
        self.lock = threading.Lock()
        self.slots: list[Adapter | None] = [None] * MOST_LOADED
        for i, (name, path, scale) in enumerate(specs):
            self.slots[i] = Adapter(i, name, path, 0.0 if init_without_apply else scale, text_only)
        self.text_only = text_only
        self.folder = folder
        self.aliases: dict[str, dict[str, float]] = {}
        self.gone: dict[str, str] = {}   # a name POST /v1/load_lora_adapter gave, taken away since: why (gone_reason)
        self.left: dict[str, str] = {}   # (v0.16) a model name of the page's that serves nothing: why (gone_reason)
        for alias, mix in (aliases or {}).items():
            for name in mix:
                if self._named(name) is None:
                    raise LoraError(f"lora: --lora-alias {alias} names {name}, which no --lora loads")
            self.aliases[alias] = dict(mix)
        if sum(1 for a in self.adapters() if a.scale != 0.0) > MOST_MIXED:
            raise LoraError(f"lora: at most {MOST_MIXED} adapters apply at once: start with --lora-init-without-apply, "
                            "or give some a scale of 0")

    @classmethod
    def from_options(cls, a, model_path: str | None) -> "Adapters | None":
        """The adapters of one model's parsed options, or None without any; LoraError for a bad option."""
        specs = getattr(a, "lora", None)
        specs = parse_specs(specs if isinstance(specs, list) else [])
        alias_texts = getattr(a, "lora_alias", None)
        alias_texts = alias_texts if isinstance(alias_texts, list) else []
        if not specs and not alias_texts:
            return None
        aliases: dict[str, dict[str, float]] = {}
        for text in alias_texts:
            alias, mix = parse_alias(text)
            if alias in aliases:
                raise LoraError(f"lora: --lora-alias {alias} is given twice")
            aliases[alias] = mix
        folder = Path(model_path).resolve().parent / FOLDER if model_path else None
        return cls(specs, aliases, getattr(a, "lora_init_without_apply", False) is True,
                   getattr(a, "lora_text_only", False) is True, folder)

    @classmethod
    def from_page(cls, block, folder: Path, strict: bool = False) -> tuple["Adapters | None", list[dict]]:
        """(Lapilli, v0.16) The adapters the page keeps for a model (check_page's form), their files taken in its adapters folder
        and nowhere else (api_path): (the Adapters, or None when the page keeps none; what was left out, [{"name", "why"}]).
        An adapter whose file is gone or no longer inside the folder is left out, and so is a model name that applies it,
        which then answers a 404 that says why (gone_reason): a setting of the page never keeps the model from starting.
        `strict` (the page's Apply): LoraError instead."""
        block = block if isinstance(block, dict) else {}
        probe = cls([], folder=folder)
        specs, lost, left = [], set(), []
        for item in block.get("adapters") or []:
            try:
                specs.append((item["name"], probe.api_path(item["file"]), float(item["scale"])))
            except LoraError as e:
                if strict:
                    raise
                lost.add(item["name"])
                left.append({"name": item["name"], "why": str(e).removeprefix("lora: ")})
        aliases: dict[str, dict[str, float]] = {}
        for alias, mix in (block.get("names") or {}).items():
            gone = [n for n, scale in mix.items() if n in lost and scale != 0.0]
            if gone:
                left.append({"name": alias, "why": f"it applies {gone[0]}, which was left out"})
                continue
            aliases[alias] = {n: float(scale) for n, scale in mix.items() if n not in lost}
        if not specs and not aliases and not left:
            return None, left
        out = cls(specs, aliases, block.get("model_alone") is True, block.get("without_image_part") is True, folder)
        for a in out.adapters():
            a.page = True
        names = block.get("names") or {}
        out.left.update({x["name"]: x["why"] for x in left if x["name"] in names})
        return out, left

    # ---- reading
    def adapters(self) -> list[Adapter]:
        return [a for a in self.slots if a is not None]

    @staticmethod
    def size(a: Adapter) -> Size | None:
        """What `a` takes on the card, read from its file once (serve/api/lora_size.py); None when unreadable."""
        if not a.size_read:
            a.size, a.size_read = size_of(a.path), True
        return a.size

    def need_mib(self, extra: Size | None = None, more: bool = False) -> int:
        """The MiB of VRAM every adapter takes on the card (tables and the scratch they share), with `extra` when `more`:
        what --lora-vram-mib must keep."""
        sizes = [self.size(a) for a in self.adapters()] + ([extra] if more else [])
        return mib(need_bytes(sizes))

    def unread(self) -> list[str]:
        """The adapters whose size the server could not read (the engine says what they are at LORA LOAD)."""
        return [a.name for a in self.adapters() if self.size(a) is None]

    def room_check(self, name, path: str, kept: int | None) -> None:
        """A hot load of `path` against the VRAM the engine keeps for adapters (`kept` MiB, kept_mib; None: no check):
        LoraError (409) with the number the next start needs when every adapter would not fit."""
        checked_name(name, "lora_name")
        if kept is None:
            return
        extra = size_of(path)
        if extra is None:                               # unread: the engine tells what it is
            return
        with self.lock:
            need = self.need_mib(extra, more=True)
        if need > kept:
            raise LoraError(f"lora: {name} does not fit in the {kept} MiB of VRAM kept for adapters (with it they need "
                            f"{need}): start the model with --lora-vram-mib {need}", 409)

    def _named(self, name) -> Adapter | None:
        return next((a for a in self.slots if a is not None and a.name == name), None)

    def alias_names(self) -> list[str]:
        with self.lock:
            return list(self.aliases)

    def alias_rows(self) -> list[tuple[str, list[str]]]:
        """(alias, the adapters it applies) of each alias, for /v1/models."""
        with self.lock:
            return [(alias, [n for n, s in mix.items() if s != 0.0]) for alias, mix in self.aliases.items()]

    def loaded_list(self) -> str:
        return ", ".join(f"{a.number} ({a.name})" for a in self.adapters()) or "none"

    def view(self) -> list[dict]:
        """GET /lora-adapters: llama.cpp's fields, then ours."""
        with self.lock:
            return [{"id": a.number, "path": a.path, "scale": a.scale, "task_name": "", "prompt_prefix": "", "name": a.name,
                     "rank": a.rank, "vram_mib": None if a.bytes is None else math.ceil(a.bytes / 2 ** 20),
                     "aliases": [alias for alias, mix in self.aliases.items() if mix.get(a.name, 0.0) != 0.0]}
                    for a in self.adapters()]

    def page_view(self) -> list[dict]:
        """(Lapilli, v0.16) The page's LoRA block, of each adapter placed: its name, its file's name, its scale for everyone,
        its rank and VRAM as the engine said at LORA LOAD (None before), and where it comes from (the page, the API or the
        command line)."""
        with self.lock:
            return [{"name": a.name, "file": re.split(r"[/\\]", a.path.rstrip("/\\") or a.path)[-1], "scale": a.scale,
                     "rank": a.rank, "vram_mib": None if a.bytes is None else math.ceil(a.bytes / 2 ** 20),
                     "from": "api" if a.from_api else "page" if a.page else "command line"} for a in self.adapters()]

    def _entry_list(self, items, what: str) -> dict[int, float]:
        """llama.cpp's list [{"id": N | "name": S, "scale": F}] as {number: scale}; LoraError otherwise."""
        if not isinstance(items, list):
            raise LoraError(f'{what}: expected a list of {{"id": N, "scale": S}}')
        out: dict[int, float] = {}
        for item in items:
            if not isinstance(item, dict):
                raise LoraError(f'{what}: expected a list of {{"id": N, "scale": S}}')
            extra = sorted(set(item) - {"id", "name", "scale"})
            if extra:
                raise LoraError(f"{what}: unexpected key {extra[0]!r}")
            if ("id" in item) == ("name" in item):
                raise LoraError(f'{what}: each entry names its adapter by "id" or by "name"')
            key = item.get("id", item.get("name"))
            if "id" in item:
                a = self.slots[key] if isinstance(key, int) and not isinstance(key, bool) and 0 <= key < MOST_LOADED else None
            else:
                a = self._named(key) if isinstance(key, str) else None
            if a is None:
                raise LoraError(f"lora: no adapter {key!r}. Loaded: {self.loaded_list()}")
            if "scale" not in item:
                raise LoraError(f'lora: adapter {a.number} ({a.name}) needs a "scale"')
            if a.number in out:
                raise LoraError(f"lora: adapter {a.number} ({a.name}) appears twice")
            out[a.number] = checked_force(item["scale"], f"adapter {a.number} ({a.name})")
        return out

    def mix(self, items, name) -> list[tuple[int, float]]:
        """A request's mix: its `lora` field `items` (None: absent), else the alias `name` asked for, else the scales for
        everyone. Sorted (number, scale) tuples, scales of 0 left out."""
        return self.resolve(items, name)[0]

    def resolve(self, items, name) -> tuple[list[tuple[int, float]], tuple | None]:
        """The mix (see mix), and what the request's run checks again (recheck): the alias it asked for and the adapters
        its mix holds; None when it holds none and names none. `name` is the alias the request was routed by (the handler's
        request_ctx.alias, None for any other name): one no longer there was unloaded while the request waited, a LoraError."""
        with self.lock:
            if items is not None:
                chosen = self._entry_list(items, "lora")
            elif isinstance(name, str) and name in self.aliases:
                chosen = {self._named(n).number: s for n, s in self.aliases[name].items() if self._named(n) is not None}
            elif isinstance(name, str):
                # (Lapilli) routed by an adapter's name that an unload took away before the request read its mix (it waited
                # for its turn, or for the model): never the scales for everyone, the model alone, under the name it asked for
                raise LoraError(f"lora: the model name {name} was unloaded while this request waited")
            else:
                chosen = {a.number: a.scale for a in self.adapters()}
            mix = sorted((n, float(s)) for n, s in chosen.items() if s != 0.0)
            if len(mix) > MOST_MIXED:
                raise LoraError(f"lora: at most {MOST_MIXED} adapters in one request")
            alias = name if isinstance(name, str) and name in self.aliases else None
            held = tuple((n, self.slots[n].serial) for n, _ in mix)
        return mix, ((alias, held) if mix or alias is not None else None)

    def recheck(self, check) -> None:
        """LoraError when an adapter changed after the request's mix was resolved and before its run (a load or an unload
        at the first gap, while it waited): the name it asked for is gone, or one of its numbers holds another adapter."""
        alias, held = check
        with self.lock:
            if alias is not None and alias not in self.aliases:
                raise LoraError(f"lora: the model name {alias} was unloaded while this request waited")
            for n, serial in held:
                a = self.slots[n] if isinstance(n, int) and 0 <= n < MOST_LOADED else None
                if a is None or a.serial != serial:
                    raise LoraError(f"lora: adapter {n} changed while this request waited: send it again")

    # ---- changing
    def set_scales(self, items) -> None:
        """POST /lora-adapters: the scales for everyone; an adapter the list leaves out goes to 0 (llama.cpp)."""
        with self.lock:
            chosen = self._entry_list(items, "lora-adapters")
            if sum(1 for s in chosen.values() if s != 0.0) > MOST_MIXED:
                raise LoraError(f"lora: at most {MOST_MIXED} adapters apply at once")
            for a in self.adapters():
                a.scale = chosen.get(a.number, 0.0)

    def api_path(self, rel) -> str:
        """POST /v1/load_lora_adapter's lora_path: a file or folder inside the adapters folder beside the models, and only
        there (no absolute path, no `..`, no link that leads out); its real path. LoraError otherwise."""
        if self.folder is None:
            raise LoraError("lora: this model has no adapters folder")
        if not isinstance(rel, str) or not rel.strip():
            raise LoraError(f"lora: lora_path: the name of a file or folder in {self.folder}")
        if "\r" in rel or "\n" in rel or "\0" in rel:
            raise LoraError("lora: lora_path cannot contain CR, LF or NUL")
        pure = PurePath(rel.replace("\\", "/"))
        if pure.is_absolute() or rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel) or ".." in pure.parts:
            raise LoraError(f"lora: {rel} is not inside the adapters folder {self.folder}")
        base = os.path.realpath(self.folder)
        real = os.path.realpath(os.path.join(base, *pure.parts))
        if not _within(real, base) or real == base:
            raise LoraError(f"lora: {rel} is not inside the adapters folder {self.folder}")
        if not os.path.exists(real):
            raise LoraError(f"lora: no such file: {rel} in {self.folder}", 404)
        # (Lapilli) what the engine opens of a PEFT adapter, a folder's two files or a .safetensors file's config beside it:
        # inside the folder too, a link in a PEFT folder led out
        if os.path.isdir(real):
            inside = [os.path.join(real, "adapter_model.safetensors"), os.path.join(real, "adapter_config.json")]
        elif real.lower().endswith(".safetensors"):
            inside = [os.path.join(os.path.dirname(real), "adapter_config.json")]
        else:
            inside = []
        for f in inside:
            if os.path.lexists(f) and not _within(os.path.realpath(f), base):
                raise LoraError(f"lora: {rel}: {os.path.basename(f)} is a link out of the adapters folder {self.folder}")
        return real

    def reserve(self, name, path: str) -> Adapter:
        """The adapter POST /v1/load_lora_adapter places: the lowest free number, scale 0 for everyone, and its name a model
        name that applies it at 1.0 (vLLM). Not placed yet; LoraError (409) without room or with the name taken."""
        checked_name(name, "lora_name")
        with self.lock:
            if self._named(name) is not None or name in self.aliases:
                raise LoraError(f"lora: the name {name} is taken", 409)
            free = next((i for i, a in enumerate(self.slots) if a is None), None)
            if free is None:
                raise LoraError(f"lora: {MOST_LOADED} adapters are loaded, the most: unload one first", 409)
            a = Adapter(free, name, path, 0.0, self.text_only, from_api=True)
            self.slots[free] = a
            self.aliases[name] = {name: 1.0}
            return a

    def release(self, a: Adapter, gone: str | None = None) -> None:
        """Forget `a` (a load that failed, or an unload): its number, and the name it gave the model. `gone`: why the
        name no longer serves, which a request naming it gets as a 404 until a load gives the name back, never the model
        alone in its place (a load that failed served nothing: none)."""
        with self.lock:
            if self.slots[a.number] is a:
                self.slots[a.number] = None
            if a.from_api and self.aliases.get(a.name) == {a.name: 1.0}:
                del self.aliases[a.name]
                if gone:
                    self.gone.pop(a.name, None)
                    self.gone[a.name] = gone
                    while len(self.gone) > GONE_KEPT:
                        del self.gone[next(iter(self.gone))]

    def leave_out(self, a: Adapter, why: str) -> list[dict]:
        """(Lapilli, v0.16) An adapter of the page's that the engine refused at a start other than the page's Apply (its file
        changed, or no longer fits): forgotten, with the model names that apply it, which then answer a 404 that says why.
        What was left out, [{"name", "why"}]: the model starts without them."""
        why = why.removeprefix("lora: ")
        out = [{"name": a.name, "why": why}]
        with self.lock:
            if self.slots[a.number] is a:
                self.slots[a.number] = None
            for alias, mix in list(self.aliases.items()):
                if mix.get(a.name, 0.0) != 0.0:
                    del self.aliases[alias]
                    self.left[alias] = f"it applies {a.name}, which was left out"
                    out.append({"name": alias, "why": self.left[alias]})
                else:
                    mix.pop(a.name, None)
        return out

    def drop_name(self, name: str, why: str) -> None:
        """(Lapilli, v0.16) A model name of the page's that the start cannot give (another model has it): it serves nothing
        for this model, and says why."""
        with self.lock:
            self.aliases.pop(name, None)
            self.left[name] = why

    def adopt(self, a: Adapter) -> Adapter:
        """(Lapilli, v0.16) An adapter POST /v1/load_lora_adapter added, carried over to the adapters a page's Apply makes: the
        lowest free number, its scale for everyone, its name still a model name that applies it at 1.0; placed after the
        page's at the start that follows. LoraError (409) without room or with its name taken (the Apply's checks say so
        before)."""
        with self.lock:
            if self._named(a.name) is not None or a.name in self.aliases:
                raise LoraError(f"lora: the name {a.name} is taken", 409)
            free = next((i for i, x in enumerate(self.slots) if x is None), None)
            if free is None:
                raise LoraError(f"lora: {MOST_LOADED} adapters are loaded, the most: unload one first", 409)
            b = Adapter(free, a.name, a.path, a.scale, self.text_only, from_api=True)
            self.slots[free] = b
            self.aliases[a.name] = {a.name: 1.0}
            return b

    def gone_reason(self, name) -> str | None:
        """The 404's sentence for a name an adapter gave the model and no longer does, else None."""
        with self.lock:   # a name loaded again serves again (a load that fails keeps it gone)
            left = self.left.get(name) if isinstance(name, str) and name not in self.aliases else None
            why = self.gone.get(name) if isinstance(name, str) and name not in self.aliases else None
        if left is not None:              # (v0.16) a name of the page's: never the model alone in its place either
            return f"lora: the model name {name} is not served ({left}): see About, Engine settings, LoRA adapters"
        return None if why is None else (f"lora: the adapter {name} is no longer loaded ({why}): load it again with "
                                         "POST /v1/load_lora_adapter")

    def to_unload(self, name) -> Adapter:
        """The adapter POST /v1/unload_lora_adapter takes away; LoraError (404) for none, (409) for one another name uses."""
        with self.lock:
            a = self._named(name) if isinstance(name, str) else None
            if a is None:
                raise LoraError(f"lora: no adapter named {name!r}. Loaded: {self.loaded_list()}", 404)
            users = [alias for alias, mix in self.aliases.items()
                     if name in mix and not (a.from_api and alias == a.name)]
            if users:
                raise LoraError(f"lora: {name} is applied by the name {users[0]}: it stays", 409)
            return a

    # ---- the engines: every running engine of the model holds every adapter (placed at each start, and by a load at a
    # gap of all of them, Service.lora_change), so one set serves a model's replicas
    def place_one(self, engine, a: Adapter) -> str | None:
        """LORA LOAD one adapter on a running engine; its note (what was left out), if any. LoraError otherwise."""
        why = cannot_apply(getattr(engine, "info", None))
        if why is not None:
            raise LoraError(why)
        try:
            out = engine.lora(f"LORA LOAD {a.number} {int(a.text_only)} {a.path}")
        except ValueError as e:
            text = str(e)
            raise LoraError(text if text.startswith("lora:") else f"lora: {text}",
                            409 if "--lora-vram-mib" in text else 400) from None
        with self.lock:
            a.rank, a.bytes = out.get("rank"), out.get("bytes")
            a.fingerprint, a.note = out.get("fingerprint"), out.get("note")
        return a.note

    def drop_one(self, engine, a: Adapter) -> None:
        """LORA DROP one adapter from a running engine; LoraError (409) when a request still runs with it."""
        try:
            engine.lora(f"LORA DROP {a.number}")
        except ValueError as e:
            text = str(e)
            raise LoraError(text if text.startswith("lora:") else f"lora: {text}", 409 if "in use" in text else 400) from None

    def load(self, engines, name, path: str, kept: int | None = None) -> tuple[Adapter, str | None]:
        """POST /v1/load_lora_adapter, at a gap of every engine of the model (`engines`, None for one not running): placed
        on each, or on none (the ones that took it drop it again). The adapter and its note. LoraError otherwise, and
        (409) when it does not fit in the `kept` MiB of VRAM the engines keep for adapters (room_check)."""
        if any(e is None for e in engines):             # the engine's verdict, or no answer: a load is never deferred
            raise LoraError("lora: the model is not loaded: load it first (POST /v1/load), then the adapter", 409)
        self.room_check(name, path, kept)
        a = self.reserve(name, path)
        took, note = [], None
        try:
            for engine in engines:
                try:
                    note = self.place_one(engine, a) or note
                except LoraError as e:
                    if "is loaded already" not in str(e):
                        raise
                    # (Lapilli) this engine kept, at this number, an adapter the server no longer holds (another card of a pool
                    # started again without it and forgot it, or a drop that failed): nothing of the server's is there, so it
                    # goes, and the new one takes the number. Before, every load took this number and failed, until that engine
                    # started again
                    self.drop_one(engine, a)
                    note = self.place_one(engine, a) or note
                took.append(engine)
        except BaseException:
            for engine in took:
                try:
                    self.drop_one(engine, a)
                except (LoraError, RuntimeError) as e:     # it ends with the engine: the next start places what is left
                    print(f"[server] warning: lora: adapter {a.number} stays on an engine until it starts again ({e})",
                          flush=True)
            self.release(a)
            raise
        return a, note

    def unload(self, engines, name) -> Adapter:
        """POST /v1/unload_lora_adapter, at a gap of every engine of the model: dropped from each running one and
        forgotten. LoraError (404, 409) as to_unload says, or the first engine's refusal (it is forgotten all the same:
        that engine drops it when it starts again)."""
        a = self.to_unload(name)
        errors = []
        for engine in engines:
            if engine is not None:
                try:
                    self.drop_one(engine, a)
                except LoraError as e:
                    errors.append(e)
        self.release(a, gone="unloaded by POST /v1/unload_lora_adapter")
        if errors:
            raise errors[0]
        return a


# ---- (Lapilli, v0.16) the page's adapters: About, Engine settings, LoRA adapters (serve/engine/settings.py "lora"), kept per
# model file and applied by a restart like the card's other settings. Their files are taken in the adapters folder beside the
# model and nowhere else, as POST /v1/load_lora_adapter's (api_path): the page is a web page, and a path of its own would make
# the engine read any file of the machine. The command line and the config file still name any path.
PAGE_KEYS = ("adapters", "model_alone", "without_image_part", "names")
# src/lora/read.cpp pickle_name: the names the engine refuses as pickle files (which can run code)
PICKLE_NAMES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
LIST_MOST = 256                       # the entries of an adapters folder the page lists, at most
LOCKED_COMMAND_LINE = "the adapters are set on the server's command line or in its config file (--lora): change it there"
LOCKED_POOL = "the adapters of a model on several engines (--gpu-mode pool) are set on its command line"
_JUDGED: dict[tuple, dict] = {}       # a file's verdict by (path, size, time, family): the page reads the folder often
_JUDGED_LOCK = threading.Lock()


def check_page(value) -> dict:
    """The page's adapters as kept: {"adapters": [{"name", "file", "scale"}], "model_alone", "without_image_part",
    "names": {NAME: {ADAPTER: SCALE}}}, by the rules of the options (8 at most, 4 applied at once, names, scales from -10 to
    10). `file` is a file or folder inside the adapters folder (api_path checks it where the folder is known). LoraError
    says why not."""
    if not isinstance(value, dict):
        raise LoraError('lora: send an object: {"adapters": [...], "names": {...}}')
    extra = sorted(set(value) - set(PAGE_KEYS))
    if extra:
        raise LoraError(f"lora: unexpected key {extra[0]!r}")
    adapters, names = value.get("adapters", []), value.get("names", {})
    model_alone, without = value.get("model_alone", False), value.get("without_image_part", False)
    if not isinstance(model_alone, bool) or not isinstance(without, bool):
        raise LoraError('lora: "model_alone" and "without_image_part" are true or false')
    if not isinstance(adapters, list):
        raise LoraError('lora: "adapters": a list of {"name", "file", "scale"}')
    out: list[dict] = []
    for item in adapters:
        if not isinstance(item, dict) or set(item) - {"name", "file", "scale"} or "name" not in item or "file" not in item:
            raise LoraError('lora: each adapter is {"name", "file", "scale"}')
        name = checked_name(item["name"], "the adapter name")
        file = item["file"]
        if not isinstance(file, str) or not file.strip():
            raise LoraError(f"lora: {name}: the name of a file or folder in the adapters folder")
        if any(a["name"] == name for a in out):
            raise LoraError(f"lora: two adapters are named {name}: give each its own")
        out.append({"name": name, "file": file, "scale": checked_force(item.get("scale", 1.0), name)})
    if len(out) > MOST_LOADED:
        raise LoraError(f"lora: {len(out)} adapters, the most is {MOST_LOADED}")
    if not model_alone and sum(1 for a in out if a["scale"] != 0.0) > MOST_MIXED:
        raise LoraError(f"lora: at most {MOST_MIXED} adapters apply at once: give some a scale of 0, or keep the model alone for "
                        "the requests that choose no adapter")
    if not isinstance(names, dict):
        raise LoraError('lora: "names": {"NAME": {"ADAPTER": SCALE}}')
    known = {a["name"] for a in out}
    kept: dict[str, dict[str, float]] = {}
    for alias, mix in names.items():
        checked_name(alias, "the model name")
        if not isinstance(mix, dict) or not mix:
            raise LoraError(f"lora: the model name {alias} applies no adapter")
        m: dict[str, float] = {}
        for n, scale in mix.items():
            if n not in known:
                raise LoraError(f"lora: the model name {alias} applies {n}, which the list does not load")
            m[n] = checked_force(scale, f"{n} in the model name {alias}")
        if sum(1 for v in m.values() if v != 0.0) > MOST_MIXED:
            raise LoraError(f"lora: the model name {alias}: at most {MOST_MIXED} adapters in one mix")
        kept[alias] = m
    return {"adapters": out, "model_alone": model_alone, "without_image_part": without, "names": kept}


@lru_cache(maxsize=1)
def _families() -> dict:
    """data/lora/names.json's families ({} when it cannot be read): the archs of each, as the engine reads them."""
    from serve.api.lora_size import NAMES
    try:
        families = json.loads(NAMES.read_text(encoding="utf-8"))["families"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return families if isinstance(families, dict) else {}


def family_of(arch) -> str | None:
    """The model family of a pack's architecture, as data/lora/names.json names them (the engine's `family`), else None."""
    families = _families()
    if not isinstance(arch, str):
        return None
    if arch in families:
        return arch
    return next((k for k, f in families.items() if arch in (f.get("archs") or [])), None)


def _shown(raw: bytes) -> str:
    """src/lora/common.cpp shown(): a name taken from a file, printable ASCII kept, every other byte as \\xNN, 160 at most."""
    out = ""
    for c in raw:
        if len(out) >= 160:
            break
        out += chr(c) if 0x20 <= c < 0x7F else f"\\x{c:02x}"
    return out + "..." if len(out) >= 160 else out


def _gguf_texts(path: Path, keys: tuple[str, ...]) -> dict[str, bytes]:
    """The string values of `keys` in a GGUF file's header, as bytes ({} for a file whose header cannot be read)."""
    from serve.api.lora_size import _STRING, _Reader, _Short, _skip_value
    out: dict[str, bytes] = {}
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            r = _Reader(f, size)
            if r.take(4) != b"GGUF" or r.u32() < 2:
                return {}
            r.u64()                                      # the tensors: their infos follow the values
            n_kv = r.u64()
            if n_kv > 1 << 20:
                return {}
            for _ in range(n_kv):
                key, t = r.string(), r.u32()
                if key in keys and t == _STRING:
                    n = r.u64()
                    if n > 1 << 20:
                        return {}
                    out[key] = r.take(n)
                else:
                    _skip_value(r, t)
    except (OSError, _Short, ValueError, struct.error, RecursionError, MemoryError):
        return {}
    return out


def refused_file(path, arch) -> str | None:
    """What the engine refuses of an adapter's file when it is certain from its name or its GGUF header, in the engine's own
    sentences (src/lora/read.cpp, src/lora/gguf.cpp): a pickle file, a GGUF that is not a LoRA adapter, or one made for
    another model family. None otherwise: the engine says the rest when it places it, and a header this cannot read is the
    engine's to judge, never refused here."""
    p = Path(path)
    name = p.name
    try:
        with open(p, "rb") as f:
            magic = f.read(4) if p.is_file() else b""
    except OSError:
        magic = b""
    if magic != b"GGUF":
        if p.is_file() and name.lower().endswith(PICKLE_NAMES):
            return f"lora: {name} is a pickle file, which can run code: use safetensors or GGUF"
        return None
    t = _gguf_texts(p, ("general.type", "adapter.type", "general.architecture"))
    if not t:
        return None
    if "general.type" not in t:
        return f"lora: {name} is not an adapter: it has no general.type"
    if t["general.type"] != b"adapter":
        return f"lora: {name} is a {_shown(t['general.type'])}, not an adapter (general.type)"
    if t.get("adapter.type") != b"lora":
        kind = _shown(t["adapter.type"]) if "adapter.type" in t else "missing"
        return f"lora: {name} is not a LoRA adapter (adapter.type {kind})"
    family = family_of(arch)
    if family is None:
        return None
    if "general.architecture" not in t:
        return f"lora: {name} does not say which model it is made for (general.architecture)"
    entry = _families().get(family)
    archs = (entry.get("archs") if isinstance(entry, dict) else None) or [family]
    made = t["general.architecture"].decode("utf-8", "replace")
    if made not in archs:
        return f"lora: {name} is made for {_shown(t['general.architecture'])}, this model is {family}"
    return None


def _judge(path: Path, kind: str, arch) -> dict:
    """One entry of the adapters folder, judged once for its size and time: {"mib", "rank", "refused"}."""
    from serve.api.lora_size import _gguf_pairs, _peft_pairs, _Short, mib, size_of
    try:
        st = (path / "adapter_model.safetensors" if path.is_dir() else path).stat()
        key = (str(path), st.st_size, st.st_mtime_ns, arch, kind)
    except OSError:
        return {"mib": None, "rank": None, "refused": None}
    with _JUDGED_LOCK:
        hit = _JUDGED.get(key)
    if hit is not None:
        return dict(hit)
    if kind == "pickle":
        out = {"mib": None, "rank": None, "refused": refused_file(path, arch)}
    else:
        refused = refused_file(path, arch) if kind == "gguf" else None
        size = None if refused else size_of(path)
        try:
            pairs = _gguf_pairs(path)[1] if kind == "gguf" else _peft_pairs(path)
        except (OSError, _Short, ValueError, UnicodeDecodeError, struct.error, TypeError, RecursionError, MemoryError):
            pairs = []
        out = {"mib": None if size is None else mib(size.tables), "rank": max((r for _, r, _, _ in pairs), default=None),
               "refused": refused}
    with _JUDGED_LOCK:
        if len(_JUDGED) >= 4 * LIST_MOST:
            _JUDGED.clear()
        _JUDGED[key] = dict(out)
    return out


def folder_entries(folder, arch) -> list[dict]:
    """The adapters folder's entries the page offers, by name: GGUF files, PEFT folders (adapter_model.safetensors beside
    adapter_config.json), a .safetensors file with its adapter_config.json beside it, and the pickle files, refused. Each
    {"file", "kind", "mib", "rank", "refused"}, judged here once (by size and time): the page shows what this says. [] for a
    folder that is not there."""
    base = Path(folder)
    try:
        items = sorted(base.iterdir(), key=lambda x: (x.name.lower(), x.name))
    except OSError:
        return []
    config_beside = (base / "adapter_config.json").is_file()
    out = []
    for p in items:
        name = p.name
        if name.startswith("."):
            continue
        if p.is_dir():
            if not ((p / "adapter_model.safetensors").is_file() and (p / "adapter_config.json").is_file()):
                continue
            kind = "peft"
        elif not p.is_file():
            continue
        elif name.lower().endswith(".gguf"):
            kind = "gguf"
        elif name.lower().endswith(".safetensors") and config_beside:
            kind = "peft"
        elif name.lower().endswith(PICKLE_NAMES):
            kind = "pickle"
        else:
            continue
        out.append({"file": name, "kind": kind, **_judge(p, kind, arch)})
        if len(out) >= LIST_MOST:
            break
    return out
