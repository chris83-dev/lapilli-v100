"""(Lapilli) The engine settings the server's own page changes: the context length and the image input. They are kept per
model file next to its conversations (modelfile.cache_dir, lapilli-settings.json) and applied by restarting the engine; at
start the command line (or --config) still wins, then the page's choice, then the defaults: images on when the file
carries a projector (`--vision dynamic` holds no VRAM at rest), and a context of DEFAULT_CONTEXT tokens (the model's own
length when shorter). People run Lapilli without anything around it, so the page is where they set it; a tool that starts
the server follows what it serves rather than passing these flags.

(v0.13, the model configurator) The same file keeps the page's DEFAULTS for the answers, for every client of this server:
the sampling (temperature, top-p, top-k, min-p, penalties) and the reasoning (effort, budget). They apply to the next request
without a restart; a request's own value still wins, and so do the command line and --config (the page cannot change
those). DEFAULT_KEYS, check_default.

(v0.13) And the drafts: a model with a drafter writes several tokens at a time; the page can turn that off (`--spec 0`), applied
by a restart like the context. Rule "C": the drafts never change an answer, only its speed; off frees the drafter's memory
for nothing else and writes slower, so on stays the default."""
import json
import os
from pathlib import Path

FILE = "lapilli-settings.json"
# (v0.13) the answers' defaults the page may set: the sampling keys a request may also give (config.SAMPLING_KEYS's rules)
# and the reasoning ones (the server's --reasoning-effort choices, and a budget in tokens, 0 = none)
SAMPLING_DEFAULT_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                         "repetition_penalty")
REASONING_DEFAULT_KEYS = ("reasoning_effort", "reasoning_budget_tokens")
DEFAULT_KEYS = SAMPLING_DEFAULT_KEYS + REASONING_DEFAULT_KEYS
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
BUDGET_MAX = 1 << 24
# without a choice. 65,536: 32,768 was short for code with thinking on Flash-Next (a model that
# keeps earlier turns' thinking in its context filled it in two exchanges); the engines with elastic caches back only
# their first 32,768 positions at start and grow on use
DEFAULT_CONTEXT = 65536
MIN_CONTEXT = 4096
VISION_FLAG = "--vision"       # the engine's flag for the in-engine encoder (`--vision dynamic` at the server)
SPEC_FLAG = "--spec"           # (v0.13) the engine's draft window; 0 runs without the drafter


def load(path) -> dict:
    """The kept settings, {} when there are none or the file cannot be read (a broken file is ignored, not fatal)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    n = data.get("max_context")
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        out["max_context"] = n
    if data.get("vision") in ("on", "off"):
        out["vision"] = data["vision"]
    if data.get("drafts") in ("on", "off"):
        out["drafts"] = data["drafts"]
    d = data.get("defaults")
    if isinstance(d, dict):                    # (v0.13) each by its rule; one it does not know or cannot accept is dropped
        kept = {}
        for k, v in d.items():
            try:
                kept[k] = check_default(k, v)
            except ValueError:
                pass
        if kept:
            out["defaults"] = kept
    return out


def check_default(key: str, value):
    """(v0.13) An answers' default the page may set, as kept (a whole float stays a float, a count an int); ValueError says
    why not. The sampling keys follow the rules every request follows (config.SAMPLING_KEYS)."""
    if key in SAMPLING_DEFAULT_KEYS:
        from serve.config import SAMPLING_KEYS
        convert, ok, expected = SAMPLING_KEYS[key]
        if isinstance(value, bool) or value is None or not ok(value):
            raise ValueError(f"{key}: expected {expected}, not {value!r}")
        return convert(value)
    if key == "reasoning_effort":
        if value not in EFFORTS:
            raise ValueError(f"reasoning_effort: one of {', '.join(EFFORTS)}, not {value!r}")
        return value
    if key == "reasoning_budget_tokens":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= BUDGET_MAX:
            raise ValueError(f"reasoning_budget_tokens: a whole number of tokens from 0 (none) to {BUDGET_MAX}, not {value!r}")
        return value
    raise ValueError(f"{key}: not a setting the page can change")


def save(path, data: dict) -> None:
    """Write the settings next to the model's conversations, whole or not at all (a temporary file renamed over it)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({k: data[k] for k in ("max_context", "vision", "drafts", "defaults") if data.get(k) not in (None, {})},
                              indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def native_context(meta: dict) -> int | None:
    """The context length the model file was made for (its `*.context_length`), None when it does not say."""
    for k, v in (meta.get("gguf_kv") or {}).items():
        if k.endswith(".context_length") and isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def default_context(native: int | None) -> int:
    return min(DEFAULT_CONTEXT, native) if native else DEFAULT_CONTEXT


def context_choices(native: int | None) -> list[int]:
    """The lengths the page offers: powers of two from MIN_CONTEXT up to the model's own length, and that length."""
    top = native or 1 << 20
    out, n = [], MIN_CONTEXT
    while n <= top:
        out.append(n)
        n *= 2
    if top not in out and top >= MIN_CONTEXT:
        out.append(top)
    return out


def check_context(n, native: int | None) -> int:
    """A context the page may ask for, as an int; ValueError says why not."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("context: a whole number of tokens")
    if n < MIN_CONTEXT:
        raise ValueError(f"context: at least {MIN_CONTEXT} tokens")
    if native and n > native:
        raise ValueError(f"context: this model reads at most {native} tokens")
    return n


def flag_given(words, flag: str) -> bool:
    return any(w == flag or w.startswith(flag + "=") for w in words)


def with_context(args: list[str], n: int) -> list[str]:
    """The engine arguments with `--max-context n`: the last one given replaced, or one added."""
    out = list(args)
    for i in range(len(out) - 1, -1, -1):
        if out[i] == "--max-context" and i + 1 < len(out):
            out[i + 1] = str(n)
            return out
        if out[i].startswith("--max-context="):
            out[i] = f"--max-context={n}"
            return out
    return out + ["--max-context", str(n)]


def with_vision(args: list[str], on: bool) -> list[str]:
    """The engine arguments with the in-engine image encoder on (one bare --vision) or off (none)."""
    out = [w for w in args if w != VISION_FLAG]
    return out + [VISION_FLAG] if on else out


def with_drafts(args: list[str], on: bool) -> list[str]:
    """(v0.13) The engine arguments without any --spec, plus `--spec 0` when the drafts are off (on: the engine's own window)."""
    out, i = [], 0
    while i < len(args):
        w = args[i]
        if w == SPEC_FLAG:
            i += 2
            continue
        if not w.startswith(SPEC_FLAG + "="):
            out.append(w)
        i += 1
    return out if on else out + [SPEC_FLAG, "0"]


def spec_of(args: list[str]) -> int | None:
    """(v0.13) The --spec the engine arguments give (the last one), None when none does or it is not a number."""
    n = None
    for i, w in enumerate(args):
        if w == SPEC_FLAG and i + 1 < len(args):
            n = args[i + 1]
        elif w.startswith(SPEC_FLAG + "="):
            n = w.split("=", 1)[1]
    try:
        return int(n) if n is not None else None
    except ValueError:
        return None


def context_of(args: list[str]) -> int | None:
    """The --max-context the engine arguments give (the last one), None when none does."""
    n = None
    for i, w in enumerate(args):
        if w == "--max-context" and i + 1 < len(args):
            n = args[i + 1]
        elif w.startswith("--max-context="):
            n = w.split("=", 1)[1]
    try:
        return int(n) if n is not None else None
    except ValueError:
        return None
