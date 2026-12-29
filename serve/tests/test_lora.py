"""(Lapilli) LoRA adapters on the server (serve/api/lora.py): the options, the names they give a model, a request's mix
(llama.cpp's `lora` field, then the name asked, then the scales for everyone), the routes, the refusals, and what reaches
the engine (the GEN line's ` lora=`, LORA LOAD and LORA DROP)."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.lora import (REQUEST_KEY, Adapters, LoraError, engine_key, key_of, parse_alias,  # noqa: E402
                            parse_specs)
from serve.config import build_parser, load_config_file, parse_settings  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class LoraEngine(MockEngine):
    """The mock engine with adapters, as an engine that says INFO lora=8 takes them: LORA LOAD and LORA DROP recorded,
    a path that ends in `refused` refused with the engine's own sentence."""

    def __init__(self, *a, lora=True, **k):
        super().__init__(*a, **k)
        # INFO lora=8: its model takes adapters; lora=0: a recent engine whose model takes none; no key: an older engine
        self.info = {"context": 4096, **({"lora": 8} if lora is True else {"lora": lora} if lora is not False else {})}
        self.commands: list[str] = []
        self.model_path = None

    def lora(self, command: str, timeout: float = 120.0) -> dict:
        self.commands.append(command)
        words = command.split(maxsplit=4)
        n = int(words[2])
        if words[1] == "DROP":
            return {"number": n, "dropped": True}
        if words[4].endswith("refused"):
            raise ValueError("lora: adapter.gguf is made for qwen35, this model is gemma4")
        if words[4].endswith("big"):                  # src/models/gemma4/lora.cpp's sentence
            raise ValueError("lora: the adapter needs 934 MiB on the card, 64 are free: start with a larger --lora-vram-mib")
        return {"number": n, "rank": 8, "tables": 25, "bytes": 3 << 20, "fingerprint": f"{n:016x}",
                **({"note": "the vision tower's 3 matrices are left out"} if words[3] == "1" else {})}


class Words(unittest.TestCase):
    def test_specs_are_numbered_in_order_with_their_names(self):
        specs = parse_specs([("--lora", "domain=lora/a.gguf"), ("--lora-scaled", "lora/b.gguf:0.5"),
                             ("--lora", "lora/peft-style/"), ("--lora-scaled", "C:\\x\\c.safetensors:-2")])
        self.assertEqual(specs, [("domain", "lora/a.gguf", 1.0), ("b", "lora/b.gguf", 0.5), ("peft-style", "lora/peft-style/", 1.0),
                                 ("c", "C:\\x\\c.safetensors", -2.0)])

    def test_bad_specs_are_named(self):
        for specs, said in (([("--lora", "a.gguf"), ("--lora", "x/a.gguf")], "two adapters are named a"),
                            ([("--lora-scaled", "a.gguf")], "takes \\[NAME=\\]FILE:SCALE"),
                            ([("--lora-scaled", "a.gguf:11")], "from -10 to 10"),
                            ([("--lora-scaled", "a.gguf:nan")], "from -10 to 10"),
                            ([("--lora", "bad name=a.gguf")], "is not a name"),
                            ([("--lora", f"a{i}.gguf") for i in range(9)], "the most is 8")):
            with self.subTest(said=said), self.assertRaisesRegex(LoraError, said):
                parse_specs(specs)

    def test_aliases(self):
        self.assertEqual(parse_alias("gemma4-q8-lora=domain:1.0,style:0.5"), ("gemma4-q8-lora", {"domain": 1.0, "style": 0.5}))
        self.assertEqual(parse_alias("x=domain"), ("x", {"domain": 1.0}))
        for bad, said in (("x", "NAME=ADAPTER"), ("x=", "NAME=ADAPTER"), ("x=a:b", "is not ADAPTER"), ("x=a,a", "twice"),
                          ("x=a:20", "from -10 to 10"), ("x=a,b,c,d,e", "at most 4")):
            with self.subTest(bad=bad), self.assertRaisesRegex(LoraError, said):
                parse_alias(bad)

    def test_engine_key_takes_the_handlers_tuples_only(self):
        self.assertEqual(engine_key([(1, 0.5), (0, 1.0)]), " lora=0:1.0,1:0.5")
        self.assertEqual(engine_key([(0, 0.0)]), "")
        self.assertEqual(engine_key([[0, 1.0]]), "")             # a body's own `_lora` (JSON lists) never reaches the engine
        self.assertEqual(engine_key([(0, 1)]), "")
        self.assertEqual(engine_key(None), "")
        self.assertEqual(ProcessEngine.sampling_keys({REQUEST_KEY: [(2, -0.25)], "temperature": 0.5}),
                         " temperature=0.5 lora=2:-0.25")
        self.assertEqual(ProcessEngine.sampling_keys({"_lora": [[2, -0.25]]}), "")
        self.assertEqual(key_of(" temperature=0.5 lora=2:-0.25 seed=3"), " lora=2:-0.25")


class Mixes(unittest.TestCase):
    def setUp(self):
        self.set = Adapters([("domain", "a.gguf", 1.0), ("style", "b.gguf", 0.5)], {"pro": {"style": 2.0}, "both": {"domain": 1.0, "style": -1.0}})

    def test_the_field_then_the_name_then_the_scales_for_everyone(self):
        self.assertEqual(self.set.mix(None, None), [(0, 1.0), (1, 0.5)])
        self.assertEqual(self.set.mix(None, "pro"), [(1, 2.0)])
        self.assertEqual(self.set.mix([{"id": 0, "scale": 0.25}], "pro"), [(0, 0.25)])      # absent from the list: 0
        self.assertEqual(self.set.mix([{"name": "style", "scale": 1}], None), [(1, 1.0)])
        self.assertEqual(self.set.mix([], "pro"), [])
        self.assertEqual(self.set.mix([{"id": 1, "scale": 0}], None), [])
        self.set.set_scales([{"id": 1, "scale": 0.75}])                                     # domain left out: 0
        self.assertEqual(self.set.mix(None, None), [(1, 0.75)])
        self.assertEqual(self.set.mix(None, "both"), [(0, 1.0), (1, -1.0)])

    def test_a_name_unloaded_after_its_request_was_routed_is_refused(self):
        # (Lapilli) the alias a request was routed by went away before it read its mix: it got the scales for everyone (the model
        # alone, or the start's adapters) under the name it asked for
        s = Adapters([("domain", "a.gguf", 1.0)])
        hot = s.reserve("hot", "b.gguf")
        self.assertEqual(s.mix(None, "hot"), [(1, 1.0)])
        s.release(hot, gone="unloaded by POST /v1/unload_lora_adapter")
        with self.assertRaisesRegex(LoraError, "^lora: the model name hot was unloaded while this request waited$"):
            s.mix(None, "hot")
        self.assertEqual(s.mix([{"id": 0, "scale": 1}], "hot"), [(0, 1.0)])     # its own field still decides
        self.assertEqual(s.mix(None, None), [(0, 1.0)])                        # routed by another name: the scales for everyone

    def test_refusals(self):
        for field, said in (({"id": 0}, "expected a list"), ([1], "expected a list"), ([{"id": 3, "scale": 1}], "no adapter 3. Loaded: 0 \\(domain\\), 1 \\(style\\)"),
                            ([{"name": "x", "scale": 1}], "no adapter 'x'"), ([{"id": 0}], 'needs a "scale"'),
                            ([{"id": 0, "name": "domain", "scale": 1}], 'by "id" or by "name"'),
                            ([{"id": 0, "scale": 1, "task": 2}], "unexpected key 'task'"),
                            ([{"id": 0, "scale": 1}, {"name": "domain", "scale": 2}], "appears twice"),
                            ([{"id": 0, "scale": 10.5}], "from -10 to 10"), ([{"id": 0, "scale": True}], "from -10 to 10"),
                            ([{"id": True, "scale": 1}], "no adapter True")):
            with self.subTest(field=field), self.assertRaisesRegex(LoraError, said):
                self.set.mix(field, None)
        five = Adapters([(f"a{i}", f"{i}.gguf", 0.0) for i in range(5)])
        with self.assertRaisesRegex(LoraError, "at most 4 adapters in one request"):
            five.mix([{"id": i, "scale": 1} for i in range(5)], None)
        with self.assertRaisesRegex(LoraError, "at most 4 adapters apply at once"):
            five.set_scales([{"id": i, "scale": 1} for i in range(5)])
        with self.assertRaisesRegex(LoraError, "at most 4 adapters apply at once"):
            Adapters([(f"a{i}", f"{i}.gguf", 1.0) for i in range(5)])
        self.assertEqual(Adapters([(f"a{i}", f"{i}.gguf", 1.0) for i in range(5)], init_without_apply=True).mix(None, None), [])
        with self.assertRaisesRegex(LoraError, "names nope, which no --lora loads"):
            Adapters([("domain", "a.gguf", 1.0)], {"x": {"nope": 1.0}})
        with self.assertRaisesRegex(LoraError, "no adapter 0. Loaded: none"):
            Adapters([]).mix([{"id": 0, "scale": 1}], None)

    def test_the_api_reads_only_in_the_adapters_folder(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "lora"
            folder.mkdir()
            (folder / "a.gguf").write_bytes(b"GGUF")
            (Path(d) / "outside.gguf").write_bytes(b"GGUF")
            s = Adapters([], folder=folder)
            self.assertEqual(s.api_path("a.gguf"), os.path.realpath(folder / "a.gguf"))
            for bad in ("/etc/passwd", "../outside.gguf", "x/../../outside.gguf", "C:\\Windows\\x.gguf", "\\\\host\\x", ""):
                with self.subTest(bad=bad), self.assertRaisesRegex(LoraError, "not inside the adapters folder|lora_path"):
                    s.api_path(bad)
            if hasattr(os, "symlink"):
                os.symlink(Path(d) / "outside.gguf", folder / "link.gguf")
                with self.assertRaisesRegex(LoraError, "not inside the adapters folder"):
                    s.api_path("link.gguf")
            with self.assertRaises(LoraError) as e:
                s.api_path("missing.gguf")
            self.assertEqual(e.exception.status, 404)
            (folder / "a\ngguf").write_bytes(b"GGUF")      # a name the engine's line would split: refused even though it exists
            for bad in ("a\ngguf", "a\rgguf", "a\r\ngguf", "a\0gguf"):
                with self.subTest(bad=bad), self.assertRaisesRegex(LoraError, "CR, LF or NUL"):
                    s.api_path(bad)
            with self.assertRaisesRegex(LoraError, "no adapters folder"):
                Adapters([]).api_path("a.gguf")

    def test_a_peft_folders_files_stay_inside_the_adapters_folder(self):
        # (Lapilli) api_path looked at the folder alone: its two files could be links out of the adapters folder, which the
        # engine then opened (docs/lora.md: no link that leads out)
        if not hasattr(os, "symlink"):
            self.skipTest("no symbolic links on this system")
        with tempfile.TemporaryDirectory() as d:
            folder, outside = Path(d) / "lora", Path(d) / "outside"
            folder.mkdir()
            outside.mkdir()
            files = ("adapter_model.safetensors", "adapter_config.json")
            for f in files:
                (outside / f).write_bytes(b"{}")
            (folder / "shared.json").write_bytes(b"{}")
            s = Adapters([], folder=folder)

            def peft(name, links):                      # a PEFT folder whose files in `links` are links to where it says
                p = folder / name
                p.mkdir()
                for f in files:
                    if f not in links:
                        (p / f).write_bytes(b"{}")
                        continue
                    try:
                        os.symlink(links[f], p / f)
                    except OSError as e:                # Windows without the right to make links
                        self.skipTest(f"no symbolic link here ({e})")
                return name
            for name, links in (("model-out", {files[0]: outside / files[0]}), ("config-out", {files[1]: outside / files[1]})):
                with self.subTest(name=name), self.assertRaisesRegex(LoraError, f"^lora: {name}: adapter_.* is a link out of "
                                                                                "the adapters folder"):
                    s.api_path(peft(name, links))
            # a .safetensors file named alone: the engine reads the config beside it, which is checked too
            peft("file-out", {files[1]: outside / files[1]})
            with self.assertRaisesRegex(LoraError, "adapter_config.json is a link out of the adapters folder"):
                s.api_path("file-out/adapter_model.safetensors")
            # links that stay inside the folder, and a GGUF file beside a stray link, are taken
            self.assertEqual(s.api_path(peft("inside", {files[1]: folder / "shared.json"})), os.path.realpath(folder / "inside"))
            (folder / "a.gguf").write_bytes(b"GGUF")
            os.symlink(outside / files[1], folder / files[1])
            self.assertEqual(s.api_path("a.gguf"), os.path.realpath(folder / "a.gguf"))


class Options(unittest.TestCase):
    def test_the_command_line(self):
        ap = build_parser()
        a = parse_settings(ap, ["--model", "m.basalt", "--lora", "domain=x/a.gguf", "--lora-scaled", "y/b.gguf:0.5",
                                "--lora-init-without-apply", "--lora-alias", "m-lora=domain:1.0", "--lora-text-only",
                                "--lora-vram-mib", "64"])
        opts, _, _, engine = a
        self.assertEqual(opts.lora, [("--lora", "domain=x/a.gguf"), ("--lora-scaled", "y/b.gguf:0.5")])
        self.assertEqual(opts.lora_alias, ["m-lora=domain:1.0"])
        self.assertTrue(opts.lora_init_without_apply and opts.lora_text_only)
        self.assertEqual(engine, ["--lora-vram-mib", "64"])                         # the engine's flag, as given
        s = Adapters.from_options(opts, "/models/m.basalt")
        self.assertEqual([(x.number, x.name, x.scale, x.text_only) for x in s.adapters()], [(0, "domain", 0.0, True), (1, "b", 0.0, True)])
        self.assertEqual(s.alias_names(), ["m-lora"])
        self.assertEqual(s.folder, Path("/models/lora").resolve())
        self.assertIsNone(Adapters.from_options(parse_settings(ap, ["--model", "m.basalt"])[0], "m.basalt"))

    def test_the_config_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.json"
            f.write_text(json.dumps({"version": 2, "models": [
                {"model": "m.basalt", "alias": "m", "lora": {"domain": "lora/a.gguf", "style": {"path": "lora/b.gguf", "scale": 0.5}},
                 "lora-init-without-apply": True, "lora-alias": {"m-lora": {"domain": 1.0}}, "lora-vram-mib": 64},
                {"model": "n.basalt", "lora": ["lora/c.gguf"], "lora-scaled": ["d=lora/d.gguf:2"], "lora-alias": ["n-x=d:-1"]}]}))
            cfg = load_config_file(str(f), build_parser())
            here = Path(os.path.abspath(d), "lora")
            argv = cfg.models[0].argv
            self.assertEqual(argv[argv.index("--alias"):], ["--alias", "m", "--lora", f"domain={here / 'a.gguf'}",
                                                            "--lora-scaled", f"style={here / 'b.gguf'}:0.5",
                                                            "--lora-init-without-apply", "--lora-alias", "m-lora=domain:1.0"])
            self.assertEqual(cfg.models[0].own_words, ["--lora-vram-mib", "64"])
            argv = cfg.models[1].argv
            self.assertEqual(argv[argv.index("--lora"):], ["--lora", str(here / "c.gguf"), "--lora-scaled", f"d={here / 'd.gguf'}:2",
                                                           "--lora-alias", "n-x=d:-1"])
            f.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", "lora": {"a": 3}}]}))
            with self.assertRaisesRegex(ValueError, "models\\[0\\].lora"):
                load_config_file(str(f), build_parser())

    def test_the_command_line_replaces_the_files_adapters(self):
        ap = build_parser()
        opts = parse_settings(ap, ["--lora", "z.gguf"], model_argv=["--model", "m.basalt", "--lora", "a.gguf"])[0]
        self.assertEqual(opts.lora, [("--lora", "z.gguf")])


class Placement(unittest.TestCase):
    def svc(self, engine, **lora):
        s = Service(engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        s.lora = Adapters(**{"specs": [("domain", "lora/a.gguf", 1.0), ("style", "lora/b.gguf", 0.5)], **lora})
        return s

    def test_every_adapter_at_each_start_in_its_number(self):
        e = LoraEngine(ByteTokenizer(), "ok")
        s = self.svc(e, text_only=True)
        s._lora_place()
        self.assertEqual(e.commands, ["LORA LOAD 0 1 lora/a.gguf", "LORA LOAD 1 1 lora/b.gguf"])
        self.assertEqual([(a.rank, a.fingerprint) for a in s.lora.adapters()], [(8, "0000000000000000"), (8, "0000000000000001")])
        s._lora_place()                                          # a restart: the new engine holds none, all go again
        self.assertEqual(len(e.commands), 4)

    def test_an_engine_that_cannot_stops_the_start(self):
        for info, said in ((False, "lora: this engine cannot apply adapters"),
                           (0, "lora: this model takes no adapters: Lapilli applies them to Gemma 4, Qwen4, Flash-Next and Tinfield-1 for now"),
                           ("0", "lora: this model takes no adapters: Lapilli applies them to Gemma 4, Qwen4, Flash-Next and Tinfield-1 for now")):
            with self.subTest(info=info):
                e = LoraEngine(ByteTokenizer(), "ok", lora=info)
                with self.assertRaises(EngineStartError) as got:
                    self.svc(e)._lora_place()
                self.assertEqual(str(got.exception), said)
                self.assertEqual(e.commands, [])

    def test_a_refusal_is_the_engines_sentence(self):
        e = LoraEngine(ByteTokenizer(), "ok")
        s = self.svc(e, specs=[("domain", "lora/refused", 1.0)])
        with self.assertRaisesRegex(EngineStartError, "^lora: adapter.gguf is made for qwen35, this model is gemma4$"):
            s._lora_place()

    def test_the_start_up_load_ends_on_a_refusal_and_a_restart_places_them_again(self):
        class Starting(LoraEngine):                     # an engine that starts and ends, as ProcessEngine does
            running = False
            starts = 0

            def alive(self):
                return self.running

            def restart(self, tries=3):
                self.running, self.starts = True, self.starts + 1

            def unload(self):
                self.running = False
        e = Starting(ByteTokenizer(), "ok")
        s = self.svc(e, specs=[("domain", "lora/a.gguf", 1.0), ("other", "lora/refused", 1.0)])
        s.start_load()
        for _ in range(200):
            if s.boot_error is not None:
                break
            threading.Event().wait(0.01)
        self.assertIsInstance(s.boot_error, EngineStartError)        # the server ends on it (serve/server.py)
        self.assertEqual(str(s.boot_error), "lora: adapter.gguf is made for qwen35, this model is gemma4")
        self.assertFalse(e.running)
        e2 = Starting(ByteTokenizer(), "ok")
        s2 = self.svc(e2)
        s2.load()
        s2.engine.unload()                              # the engine ended: the next request starts it again
        s2.load()
        self.assertEqual(e2.starts, 2)
        self.assertEqual(e2.commands, ["LORA LOAD 0 0 lora/a.gguf", "LORA LOAD 1 0 lora/b.gguf"] * 2)

    def test_an_adapter_the_api_added_that_the_engine_no_longer_takes_is_forgotten_at_a_restart(self):
        # (Lapilli) its file went away (or no longer fits): every request started the engine again and failed on it, the model
        # alone too, until someone unloaded it. Now it is forgotten with a warning, the model starts, and its name says why.
        # An adapter of the start still stops the start.
        class Gone(LoraEngine):                         # an engine that starts and ends, and refuses the files in `refuse`
            running, starts, refuse = False, 0, ()

            def alive(self):
                return self.running

            def restart(self, tries=3):
                self.running, self.starts = True, self.starts + 1

            def unload(self):
                self.running = False

            def lora(self, command, timeout=120.0):
                path = command.split(maxsplit=4)[-1]
                if command.startswith("LORA LOAD") and path in self.refuse:
                    self.commands.append(command)
                    raise ValueError(f"lora: no such file: {path}")
                return super().lora(command, timeout)
        e = Gone(ByteTokenizer(), "ok")
        s = self.svc(e)
        s.load()
        hot, _ = s.lora.load([e], "hot", "lora/hot.gguf")
        self.assertEqual((hot.number, hot.from_api), (2, True))
        e.refuse = ("lora/hot.gguf",)
        e.unload()                                      # it ended (an idle unload, a crash): the next request starts it
        s.load()
        self.assertEqual((e.running, e.starts), (True, 2))
        self.assertEqual(e.commands[-3:], ["LORA LOAD 0 0 lora/a.gguf", "LORA LOAD 1 0 lora/b.gguf", "LORA LOAD 2 0 lora/hot.gguf"])
        self.assertEqual([a.name for a in s.lora.adapters()], ["domain", "style"])
        self.assertNotIn("hot", s.served_names())
        self.assertEqual(s.lora.gone_reason("hot"), "lora: the adapter hot is no longer loaded (the engine refused it when it "
                         "started again: lora: no such file: lora/hot.gguf): load it again with POST /v1/load_lora_adapter")
        e.refuse = ("lora/a.gguf",)                     # one of the start: the start stops, with the engine's sentence
        e.unload()
        with self.assertRaisesRegex(EngineStartError, "^lora: no such file: lora/a.gguf$"):
            s.load()
        self.assertFalse(e.running)


class Http(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        (Path(self.dir.name) / "lora").mkdir()
        for name in ("new.gguf", "refused", "big"):
            (Path(self.dir.name) / "lora" / name).write_bytes(b"GGUF")
        tok = ByteTokenizer()
        self.engine = LoraEngine(tok, "ok", max_context=4096)
        self.engine.model_path = str(Path(self.dir.name) / "m.basalt")
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
        self.svc.lora = Adapters([("domain", "lora/a.gguf", 1.0), ("style", "lora/b.gguf", 0.5)],
                                 {"m-lora": {"domain": 1.0}, "m-style": {"style": 2.0}}, init_without_apply=True,
                                 folder=Path(self.dir.name) / "lora")
        self.httpd = serve(Router([self.svc]), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def call(self, path, body=None, method=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode() or "null")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read().decode() or "null")

    def chat(self, model="m", path="/v1/chat/completions", **extra):
        body = {"model": model, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}], **extra}
        if path == "/v1/completions":
            body = {"model": model, "max_tokens": 4, "prompt": "hi", **extra}
        elif path == "/v1/responses":
            body = {"model": model, "max_output_tokens": 4, "input": "hi", **extra}
        return self.call(path, body)

    def sent(self):
        return self.engine.requests[-1][1].get(REQUEST_KEY)

    def test_each_route_carries_the_mix(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages"):
            for model, extra, mix in (("m", {}, []), ("m-lora", {}, [(0, 1.0)]), ("m-style", {}, [(1, 2.0)]),
                                      ("m-lora", {"lora": [{"id": 1, "scale": 0.25}]}, [(1, 0.25)]),
                                      ("m", {"lora": [{"name": "domain", "scale": -1}]}, [(0, -1.0)])):
                with self.subTest(path=path, model=model, extra=extra):
                    code, body = self.chat(model, path, **extra)
                    self.assertEqual(code, 200, body)
                    self.assertEqual(self.sent(), mix)
                    self.assertEqual(body.get("model"), model)           # the reply names the name asked for

    def test_a_bad_field_is_a_400_before_the_stream(self):
        for field, said in (([{"id": 5, "scale": 1}], "no adapter 5. Loaded: 0 (domain), 1 (style)"),
                            ([{"id": 0, "scale": 99}], "from -10 to 10"), ({"id": 0}, "expected a list")):
            for stream in (False, True):
                with self.subTest(field=field, stream=stream):
                    n = len(self.engine.requests)
                    code, body = self.chat("m", lora=field, stream=stream)
                    self.assertEqual(code, 400, body)
                    self.assertIn(said, body["error"]["message"])
                    self.assertEqual(len(self.engine.requests), n)

    def test_a_body_cannot_bring_its_own_mix(self):
        self.assertEqual(self.chat("m", _lora=[[0, 1.0]])[0], 200)
        self.assertEqual(self.sent(), [])
        self.assertEqual(ProcessEngine.sampling_keys(self.engine.requests[-1][1]).count("lora="), 0)

    def test_an_engine_that_cannot_says_so(self):
        for info, said in ((None, "lora: this engine cannot apply adapters"),
                           (0, "lora: this model takes no adapters: Lapilli applies them to Gemma 4, Qwen4, Flash-Next and Tinfield-1 for now"),
                           ("0", "lora: this model takes no adapters: Lapilli applies them to Gemma 4, Qwen4, Flash-Next and Tinfield-1 for now")):
            with self.subTest(info=info):
                if info is None:
                    self.engine.info.pop("lora", None)
                else:
                    self.engine.info["lora"] = info
                for path in ("/v1/chat/completions", "/v1/completions"):
                    code, body = self.chat("m-lora", path)
                    self.assertEqual(code, 400, body)
                    self.assertEqual(body["error"]["message"], said)
                    code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
                    self.assertEqual((code, body["error"]["message"]), (400, said))
                self.assertEqual(self.chat("m")[0], 200)             # the model alone still answers
        self.engine.info["lora"] = 8
        self.assertEqual(self.chat("m-lora")[0], 200)

    def test_models_lists_each_name(self):
        code, body = self.call("/v1/models")
        self.assertEqual(code, 200)
        rows = {m["id"]: m for m in body["data"]}
        self.assertEqual(set(rows), {"m", "m-lora", "m-style"})
        self.assertEqual((rows["m-lora"]["parent"], rows["m-lora"]["root"]), ("m", "domain"))
        self.assertEqual(rows["m-style"]["status"], rows["m"]["status"])
        self.assertEqual(self.call("/v1/models/m-style")[1]["root"], "style")

    def test_the_scales_for_everyone(self):
        code, body = self.call("/lora-adapters")
        self.assertEqual(code, 200)
        self.assertEqual([(a["id"], a["name"], a["scale"], a["path"]) for a in body], [(0, "domain", 0.0, "lora/a.gguf"), (1, "style", 0.0, "lora/b.gguf")])
        self.assertEqual(body[0]["aliases"], ["m-lora"])
        self.assertEqual(set(body[0]), {"id", "path", "scale", "task_name", "prompt_prefix", "name", "rank", "vram_mib", "aliases"})
        self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        row = self.call("/lora-adapters")[1][2]
        self.assertEqual((row["name"], row["rank"], row["vram_mib"], row["scale"]), ("new", 8, 3, 0.0))
        self.assertEqual(self.call("/lora-adapters", [{"id": 0, "scale": 0.5}]), (200, {"success": True}))
        self.chat("m")
        self.assertEqual(self.sent(), [(0, 0.5)])
        self.chat("m-style")
        self.assertEqual(self.sent(), [(1, 2.0)])                # a name keeps its own mix
        code, body = self.call("/lora-adapters", [{"id": 0, "scale": 50}])
        self.assertEqual(code, 400, body)
        self.assertEqual(self.call("/lora-adapters", {"id": 0})[0], 400)

    def test_load_and_unload(self):
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["id"], 2)
        self.assertEqual(self.engine.commands[-1], f"LORA LOAD 2 0 {os.path.realpath(Path(self.dir.name) / 'lora' / 'new.gguf')}")
        self.chat("new")
        self.assertEqual(self.sent(), [(2, 1.0)])                # its name is a model name, at 1.0 (vLLM)
        self.chat("m")
        self.assertEqual(self.sent(), [])                         # the model's own name: scale 0 for everyone
        self.assertIn("new", {m["id"] for m in self.call("/v1/models")[1]["data"]})
        for body, code, said in (({"lora_name": "new", "lora_path": "new.gguf"}, 409, "the name new is taken"),
                                 ({"lora_name": "domain", "lora_path": "new.gguf"}, 409, "the name domain is taken"),
                                 ({"lora_name": "m", "lora_path": "new.gguf"}, 409, "the name m is taken"),
                                 ({"lora_name": "x", "lora_path": "../m.basalt"}, 400, "not inside the adapters folder"),
                                 ({"lora_name": "x", "lora_path": "/etc/passwd"}, 400, "not inside the adapters folder"),
                                 ({"lora_name": "x", "lora_path": "gone.gguf"}, 404, "no such file"),
                                 ({"lora_name": "x", "lora_path": "refused"}, 400, "made for qwen35"),
                                 ({"lora_name": "x", "lora_path": "big"}, 409, "start with a larger --lora-vram-mib"),
                                 ({"lora_name": "bad name", "lora_path": "new.gguf"}, 400, "is not a name")):
            with self.subTest(body=body):
                got, answer = self.call("/v1/load_lora_adapter", body)
                self.assertEqual(got, code, answer)
                self.assertIn(said, answer["error"]["message"])
        self.assertEqual([a.name for a in self.svc.lora.adapters()], ["domain", "style", "new"])   # a refused one leaves nothing
        code, body = self.call("/v1/unload_lora_adapter", {"lora_name": "domain"})
        self.assertEqual(code, 409, body)
        self.assertIn("applied by the name m-lora", body["error"]["message"])
        self.assertEqual(self.call("/v1/unload_lora_adapter", {"lora_name": "nope"})[0], 404)
        code, body = self.call("/v1/unload_lora_adapter", {"lora_name": "new"})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.commands[-1], "LORA DROP 2")
        self.assertNotIn("new", {m["id"] for m in self.call("/v1/models")[1]["data"]})
        # (Lapilli) the name an unload took away: a 404 that says so, never the model alone in its place (#456 serves
        # unknown names, and a client set on "new" would read the model's words as its adapter's)
        n = len(self.engine.requests)                            # what reached the engine to generate (commands: LORA lines only)
        code, body = self.chat("new")
        self.assertEqual(code, 404, body)
        self.assertIn("lora: the adapter new is no longer loaded (unloaded by POST /v1/unload_lora_adapter)",
                      body["error"]["message"])
        code, body = self.chat("new", path="/v1/messages")
        self.assertEqual((code, body["error"]["type"]), (404, "not_found_error"), body)
        self.assertEqual(len(self.engine.requests), n)            # neither of them reached the engine
        code, body = self.chat("never-heard-of")                 # one model: a name never given is still its (#456)
        self.assertEqual((code, body["model"], self.sent()), (200, "m", []))
        self.assertEqual(self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})[0], 200)
        code, body = self.chat("new")                            # loaded again: the name serves again
        self.assertEqual((code, body["model"]), (200, "new"), body)

    def test_an_unload_while_a_request_waits_for_the_model_refuses_it(self):
        # (Lapilli) the request was routed by "new"; the unload took the gap while it waited for its turn or for the model, before
        # it read its mix: it got the model alone, 200, its reply named "new"
        self.assertEqual(self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})[0], 200)
        load, n = self.svc.load, len(self.engine.requests)

        def load_after_an_unload():
            self.svc.load = load
            self.svc.lora_change(lambda engines: self.svc.lora.unload(engines, "new"))
            return load()
        self.svc.load = load_after_an_unload
        code, body = self.chat("new")
        self.assertEqual(code, 400, body)
        self.assertEqual(body["error"]["message"], "lora: the model name new was unloaded while this request waited")
        self.assertEqual(len(self.engine.requests), n)
        code, body = self.chat("new")                            # sent again: the name is gone, and says so
        self.assertEqual(code, 404, body)

    def test_an_engine_not_running_takes_no_load_and_a_sleeping_one_wakes(self):
        self.assertEqual(self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})[0], 200)
        sent = len(self.engine.commands)
        self.engine.alive = lambda: False
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "big", "lora_path": "big"})
        self.assertEqual(code, 409, body)
        self.assertEqual(body["error"]["message"], "lora: the model is not loaded: load it first (POST /v1/load), then the adapter")
        self.assertEqual([a.name for a in self.svc.lora.adapters()], ["domain", "style", "new"])
        self.assertEqual(self.call("/v1/unload_lora_adapter", {"lora_name": "new"})[0], 200)   # nothing to drop: forgotten
        self.assertEqual(len(self.engine.commands), sent)
        self.assertEqual([a.name for a in self.svc.lora.adapters()], ["domain", "style"])
        self.engine.alive = lambda: True
        self.engine.asleep, self.engine.restore_s, woke = True, 0.0, []

        def wake(vram_check=None):
            woke.append(self.engine.commands[:])
            self.engine.asleep = False
        self.engine.wake = wake
        before = self.engine.commands[:]
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual(code, 200, body)
        self.assertEqual(woke, [before])                            # woken before its command
        self.assertEqual(self.engine.commands[len(before):], [f"LORA LOAD 2 0 {os.path.realpath(Path(self.dir.name) / 'lora' / 'new.gguf')}"])

    def test_eight_at_most(self):
        for i in range(6):
            (Path(self.dir.name) / "lora" / f"x{i}.gguf").write_bytes(b"GGUF")
            self.assertEqual(self.call("/v1/load_lora_adapter", {"lora_name": f"x{i}", "lora_path": f"x{i}.gguf"})[0], 200)
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "y", "lora_path": "new.gguf"})
        self.assertEqual(code, 409, body)
        self.assertIn("8 adapters are loaded", body["error"]["message"])

    def test_a_change_waits_for_the_running_request(self):
        self._waits()

    def test_a_change_waits_for_the_running_requests_of_several_slots(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        tok = ByteTokenizer()
        self.engine = LoraEngine(tok, "ok", max_context=4096, batch=2)      # requests that run beside one another hold no fifo
        self.engine.model_path = str(Path(self.dir.name) / "m.basalt")
        lora = self.svc.lora
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
        self.svc.lora = lora
        self.httpd = serve(Router([self.svc]), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self._waits()

    def _waits(self):
        slow = threading.Event()
        real = self.engine.generate

        def held(*a, **k):
            slow.wait(5)
            yield from real(*a, **k)
        self.engine.generate = held
        answer = []
        t = threading.Thread(target=lambda: answer.append(self.chat("m")))
        t.start()
        for _ in range(100):                                      # the request is running
            if self.svc.status.get("busy") or self.svc.live_reqs:
                break
            threading.Event().wait(0.02)
        loaded = []
        u = threading.Thread(target=lambda: loaded.append(self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})))
        u.start()
        threading.Event().wait(0.3)
        self.assertEqual(loaded, [])                              # it waits for the gap
        self.assertNotIn("LORA LOAD 2 0", " ".join(self.engine.commands))
        slow.set()
        t.join(10)
        u.join(10)
        self.assertEqual(answer[0][0], 200)
        self.assertEqual(loaded[0][0], 200, loaded)


class ChangedWhileWaiting(unittest.TestCase):
    """A load or an unload lands at the first gap; a request that resolved its mix before it and runs after it is refused
    when its name is gone or one of its numbers holds another adapter now, and never runs with an adapter it did not ask."""

    def setUp(self):
        self.lora = Adapters([("domain", "lora/a.gguf", 0.0)], {"m-lora": {"domain": 1.0}})

    def swap(self):
        """vLLM's routes: `new` loaded at number 1, asked for, then unloaded and `other` loaded at the same number."""
        new = self.lora.reserve("new", "lora/new.gguf")
        asked = {"by name": self.lora.resolve(None, "new"), "by number": self.lora.resolve([{"id": 1, "scale": 1}], None),
                 "untouched": self.lora.resolve(None, "m-lora")}
        self.lora.release(new)
        self.assertEqual(self.lora.reserve("other", "lora/other.gguf").number, 1)
        return asked

    def test_the_check(self):
        asked = self.swap()
        with self.assertRaisesRegex(LoraError, "^lora: the model name new was unloaded while this request waited$"):
            self.lora.recheck(asked["by name"][1])
        with self.assertRaisesRegex(LoraError, "^lora: adapter 1 changed while this request waited: send it again$"):
            self.lora.recheck(asked["by number"][1])
        self.lora.recheck(asked["untouched"][1])
        self.assertIsNone(self.lora.resolve(None, None)[1])           # no adapter, no name: nothing to check

    def run_with(self, check, batch, raw):
        tok = ByteTokenizer()
        e = LoraEngine(tok, "ok", batch=batch)
        s = Service(e, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
        s.lora = self.lora
        sampling = {REQUEST_KEY: [(1, 1.0)], "_lora_check": check}
        if raw:
            out = s.run_raw("hi", 4, sampling, threading.Event())
        else:
            out = s.run(tok.encode("hi"), False, [], 4, sampling, threading.Event())
        try:
            for _ in out:
                pass
        finally:
            self.assertEqual(s.live_reqs, {})
            self.assertFalse(s.status.get("busy"))
        return e.requests

    def test_each_path_refuses_before_the_engine(self):
        asked = self.swap()
        for batch in (0, 2):
            for raw in (False, True):
                with self.subTest(batch=batch, raw=raw):
                    for key in ("by name", "by number"):
                        e_requests = []
                        with self.assertRaisesRegex(LoraError, "while this request waited"):
                            e_requests = self.run_with(asked[key][1], batch, raw)
                        self.assertEqual(e_requests, [])
                    self.assertEqual(len(self.run_with(asked["untouched"][1], batch, raw)), 1)
                    self.assertEqual(len(self.run_with([None, ((1, 0),)], batch, raw)), 1)   # a body's list is not a check


    def test_several_slots_wait_out_a_change_once_they_count_as_running(self):
        """The raw path counts a request as running after its load, out of the fifo: a change that took the fifo in
        between ends before the check (the fifo is taken again once the request counts)."""
        from serve.util.turn import Turn
        asked = self.swap()
        for raw in (False, True):
            tok = ByteTokenizer()
            s = Service(LoraEngine(tok, "ok", batch=2), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                        model_name="m")
            s.lora = self.lora
            seen = []

            class Watched(Turn):
                def acquire(self, *a, **k):
                    seen.append(bool(s.live_reqs))
                    return super().acquire(*a, **k)
            s.fifo = Watched()
            sampling = {REQUEST_KEY: [(0, 1.0)], "_lora_check": asked["untouched"][1]}
            out = s.run_raw("hi", 4, sampling, threading.Event()) if raw else \
                s.run(tok.encode("hi"), False, [], 4, sampling, threading.Event())
            for _ in out:
                pass
            with self.subTest(raw=raw):
                self.assertIn(True, seen)


class Pool(unittest.TestCase):
    """--gpu-mode pool: one Service a card, one set of adapters and names for all; a change reaches every engine at once."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        (Path(self.dir.name) / "lora").mkdir()
        for name in ("new.gguf", "refused"):
            (Path(self.dir.name) / "lora" / name).write_bytes(b"GGUF")
        tok = ByteTokenizer()
        self.engines = [LoraEngine(tok, "ok", max_context=4096) for _ in range(2)]
        self.svcs = [Service(e, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
                     for e in self.engines]
        self.svcs[0].lora = Adapters([("domain", "lora/a.gguf", 0.0)], {"m-lora": {"domain": 1.0}},
                                     folder=Path(self.dir.name) / "lora")
        self.svcs[0].gpu_index, self.svcs[1].gpu_index = 0, 1      # as server.py sets them before sharing
        self.svcs[1].share_model_state(self.svcs[0])
        self.httpd = serve(Router([self.svcs[0]], pools={self.svcs[0]: self.svcs}), port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    call = Http.call

    def test_one_set_for_every_engine(self):
        self.assertIs(self.svcs[1].lora, self.svcs[0].lora)
        for s in self.svcs:
            s._lora_place()
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual(code, 200, body)
        self.assertEqual([e.commands[-1].split()[:3] for e in self.engines], [["LORA", "LOAD", "1"]] * 2)
        self.assertEqual(self.call("/lora-adapters", [{"name": "new", "scale": 0.5}])[0], 200)
        self.assertEqual([a.scale for a in self.svcs[1].lora.adapters()], [0.0, 0.5])
        code, body = self.call("/v1/unload_lora_adapter", {"lora_name": "new"})
        self.assertEqual(code, 200, body)
        self.assertEqual([e.commands[-1] for e in self.engines], ["LORA DROP 1"] * 2)

    def test_a_load_one_engine_refuses_leaves_none(self):
        real = self.engines[1].lora

        def second_refuses(command, timeout=120.0):
            if command.startswith("LORA LOAD"):
                raise ValueError("lora: the adapter needs 934 MiB on the card, 64 are free: start with a larger --lora-vram-mib")
            return real(command, timeout)
        self.engines[1].lora = second_refuses
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual(code, 409, body)
        self.assertEqual(self.engines[0].commands[-2:], [f"LORA LOAD 1 0 {os.path.realpath(Path(self.dir.name) / 'lora' / 'new.gguf')}",
                                                         "LORA DROP 1"])
        self.assertEqual([a.name for a in self.svcs[0].lora.adapters()], ["domain"])
        self.assertNotIn("new", {m["id"] for m in self.call("/v1/models")[1]["data"]})

    def test_a_number_an_engine_kept_after_the_server_forgot_it_is_taken_back(self):
        # (Lapilli) the adapters of the API are forgotten when an engine starts again without them (the file went away); the other
        # cards' engines keep theirs at the same number. Every later load took that number, and the engine that kept it refused
        # it ("is loaded already"), until it started again itself
        places = [set(), set()]

        def engine(i, real):
            def lora(command, timeout=120.0):
                w = command.split(maxsplit=4)
                n = int(w[2])
                if w[1] == "LOAD" and n in places[i]:
                    raise ValueError(f"lora: adapter {n} is loaded already: drop it first")
                out = real(command, timeout)
                (places[i].add if w[1] == "LOAD" else places[i].discard)(n)
                return out
            return lora
        for i, e in enumerate(self.engines):
            e.lora = engine(i, e.lora)
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})
        self.assertEqual((code, places), (200, [{1}, {1}]), body)
        new = next(a for a in self.svcs[0].lora.adapters() if a.name == "new")
        self.svcs[0].lora.release(new, gone="the engine refused it when it started again")   # what a start of the first card does
        places[0].clear()
        (Path(self.dir.name) / "lora" / "other.gguf").write_bytes(b"GGUF")
        code, body = self.call("/v1/load_lora_adapter", {"lora_name": "other", "lora_path": "other.gguf"})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["id"], 1)
        self.assertEqual(self.engines[1].commands[-2:], ["LORA DROP 1", f"LORA LOAD 1 0 {os.path.realpath(Path(self.dir.name) / 'lora' / 'other.gguf')}"])
        self.assertEqual(places, [{1}, {1}])

    def test_a_change_waits_for_every_engine(self):
        self.svcs[1].status["busy"] = True                     # a reply runs on the second card
        got = []
        u = threading.Thread(target=lambda: got.append(self.call("/v1/load_lora_adapter", {"lora_name": "new", "lora_path": "new.gguf"})))
        u.start()
        threading.Event().wait(0.4)
        self.assertEqual((got, self.engines[0].commands, self.engines[1].commands), ([], [], []))
        self.svcs[1].status["busy"] = False
        u.join(10)
        self.assertEqual(got[0][0], 200, got)
        self.assertEqual([len(e.commands) for e in self.engines], [1, 1])


class Names(unittest.TestCase):
    def svc(self, name, aliases):
        tok = ByteTokenizer()
        s = Service(LoraEngine(tok, f"from {name}"), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=name)
        s.lora = Adapters([("domain", "a.gguf", 0.0)], {a: {"domain": 1.0} for a in aliases})
        return s

    def test_two_models_each_answer_their_names(self):
        a, b = self.svc("a", ["a-lora"]), self.svc("b", ["b-lora"])
        router = Router([a, b])
        self.assertIs(router.service_for("a-lora"), a)
        self.assertIs(router.service_for("b-lora"), b)
        self.assertIsNone(router.service_for("c-lora"))
        self.assertEqual([m["id"] for m in router.models()], ["a", "a-lora", "b", "b-lora"])

    def test_a_name_of_two_models_stops_the_start(self):
        from serve.server import ModelError, check_models
        check_models([self.svc("a", ["x"]), self.svc("b", ["y"])])
        for a, b in ((["x"], ["x"]), (["b"], []), ([], ["a"])):
            # the alias first (the name is taken), or the model's own name after another's alias (names two models)
            with self.subTest(a=a, b=b), self.assertRaisesRegex(ModelError, "the name is taken by a model|names two models"):
                check_models([self.svc("a", a), self.svc("b", b)])

    def test_the_names_are_known_while_the_model_starts(self):
        from serve.startup import Registry
        reg = Registry([("m", "m.basalt", 4096, [("m-lora", ["domain"])])])
        self.assertIs(reg.slot_for("m-lora"), reg.slots[0])
        rows = [reg.placeholder(reg.slots[0], 0), *reg.alias_placeholders(reg.slots[0], 0)]
        self.assertEqual([(r["id"], r.get("parent"), r.get("root"), r["status"]["value"]) for r in rows],
                         [("m", None, None, "starting"), ("m-lora", "m", "domain", "starting")])


def synthetic():
    """tools/lora/synthetic.py, the writers the engine's reader tests use: adapters as PEFT and llama.cpp write them."""
    spec = importlib.util.spec_from_file_location("lora_synthetic", ROOT / "tools" / "lora" / "synthetic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def r8(r):
    return (r + 7) // 8 * 8


def table(rank, k, n):                                   # basalt::lora::table_bytes, written out again
    return -(-2 * r8(rank) * k // 256) * 256 + -(-2 * n * r8(rank) // 256) * 256


# (Gemma 4 module, its GGUF name, rank, k, n) on two layers: q, k and v of ranks 4, 12 and 8 (one stack of 32), gate and
# up of 16 and 17 (one stack of 40, the widest), down of 24 and the attention's output of 8 (each alone)
GEMMA4_PAIRS = [(l, mod, gg, r, k, n) for l in (0, 1) for mod, gg, r, k, n in (
    ("self_attn.q_proj", "attn_q", 4, 64, 128), ("self_attn.k_proj", "attn_k", 12, 64, 64), ("self_attn.v_proj", "attn_v", 8, 64, 64),
    ("self_attn.o_proj", "attn_output", 8, 128, 64), ("mlp.gate_proj", "ffn_gate", 16, 64, 96), ("mlp.up_proj", "ffn_up", 17, 64, 96),
    ("mlp.down_proj", "ffn_down", 24, 96, 64))]


def write_adapter(folder: Path, form: str, pairs=GEMMA4_PAIRS, arch="gemma4") -> Path:
    import numpy as np
    syn = synthetic()
    rng = np.random.default_rng(7)
    made = [(l, mod, gg, rng.standard_normal((r, k)).astype(np.float32), rng.standard_normal((n, r)).astype(np.float32))
            for l, mod, gg, r, k, n in pairs]
    if form == "gguf":
        path = folder / "a.gguf"
        syn.write_gguf(path, arch, 16.0, [(f"blk.{l}.{gg}.weight" if l is not None else f"{gg}.weight", a, b)
                                          for l, mod, gg, a, b in made])
    else:
        path = folder / "peft"
        syn.write_peft(path, syn.peft_config(8, 16), [(f"model.layers.{l}.{mod}" if l is not None else mod, a, b)
                                                      for l, mod, gg, a, b in made])
    return path


class Room(unittest.TestCase):
    """(Lapilli) The VRAM the adapters take on the card, read from their files (serve/api/lora_size.py), kept by the engine
    (--lora-vram-mib): the start's computed or checked, a hot load held against it."""

    def test_the_count_is_the_engines(self):
        from serve.api.lora_size import SCRATCH_ROWS, Size, mib, need_bytes, size_of
        tables = sum(table(r, k, n) for _, _, _, r, k, n in GEMMA4_PAIRS)
        hr = r8(16) + r8(17)                    # gate and up of a layer: one stack, wider than q, k and v (32) and down (24)
        with tempfile.TemporaryDirectory() as d:
            for form in ("gguf", "peft"):
                with self.subTest(form=form):
                    self.assertEqual(size_of(write_adapter(Path(d) / form, form) if form == "peft"
                                             else write_adapter(Path(d), form)), Size(tables, hr))
            # llama.cpp's fused pair (A stacked, the rank doubled) is two tables on Qwen 3.5, each with the whole A
            fused = write_adapter(Path(d) / "q", "gguf", [(0, "", "attn_qkv_gate", 16, 64, 96)], arch="qwen35") \
                if (Path(d) / "q").mkdir() is None else None
            self.assertEqual(size_of(fused).tables, 2 * -(-2 * 16 * 64 // 256) * 256 + -(-2 * 96 * 16 // 256) * 256 + 256)
            (Path(d) / "junk.gguf").write_bytes(b"GGUF\x03\x00\x00\x00" + b"\xff" * 16)
            self.assertIsNone(size_of(Path(d) / "junk.gguf"))
            self.assertIsNone(size_of(Path(d) / "none.gguf"))
        self.assertEqual(need_bytes([None]), 0)
        self.assertEqual(need_bytes([Size(1000, 8), Size(24, 24)]), 1024 + SCRATCH_ROWS * (16 * 24 + 20))
        self.assertEqual((mib(1 << 20), mib((1 << 20) + 1)), (1, 2))

    def test_a_malformed_or_lying_header_is_unread(self):
        # (Lapilli) a PEFT header whose shapes are not whole numbers, or nested past Python's recursion, raised out of size_of:
        # a hot load got no HTTP answer at all, and the start's checks crashed the whole server. A header that promises more
        # than its file asked for a room of 2^31 MiB. All are unread now: the engine says what they are, with its sentence
        import struct
        from serve.api.lora import start_room
        from serve.api.lora_size import size_of
        m = "base_model.model.model.language_model.layers.0.self_attn.o_proj"

        def peft(folder: Path, header: bytes) -> Path:
            folder.mkdir()
            (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
            (folder / "adapter_config.json").write_text('{"peft_type": "LORA", "r": 4}')
            return folder

        def shapes(a, b) -> bytes:
            return json.dumps({f"{m}.lora_A.weight": {"dtype": "F32", "shape": a, "data_offsets": [0, 0]},
                               f"{m}.lora_B.weight": {"dtype": "F32", "shape": b, "data_offsets": [0, 0]}}).encode()

        def text(s: str) -> bytes:                     # a GGUF string: its length, then its bytes
            return struct.pack("<Q", len(s)) + s.encode()
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "lora"
            folder.mkdir()
            bad = {"null": peft(folder / "null", shapes([None, 128], [64, None])),
                   "list": peft(folder / "list", shapes([[4], 128], [64, [4]])),
                   "deep": peft(folder / "deep", b'{"a": ' + b"[" * 100000 + b"]" * 100000 + b"}"),
                   "lying": peft(folder / "lying", shapes([512, 1 << 40], [1 << 40, 512]))}
            lying_gguf = folder / "lying.gguf"              # tensor infos alone, which promise far more than the file holds
            lying_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + text("general.architecture") + struct.pack("<I", 8)
                                   + text("gemma4") + text("blk.0.attn_q.weight.lora_a") + struct.pack("<IQQIQ", 2, 64, 512, 0, 0)
                                   + text("blk.0.attn_q.weight.lora_b") + struct.pack("<IQQIQ", 2, 512, 1 << 40, 0, 0))
            for name, path in (*bad.items(), ("lying.gguf", lying_gguf)):
                with self.subTest(header=name):
                    self.assertIsNone(size_of(path))
            with self.subTest(start="null"):        # the start: the model's checks go on, and say the size was not read
                self.assertEqual(start_room(Adapters([("null", str(bad["null"]), 1.0)]), None, {"--lora-vram-mib"}),
                                 ([], ["lora: the server could not read the size of null: the engine says what it is when it "
                                       "places it"]))
            # a hot load: an answer, the engine's (this stand-in takes any file), never a connection closed on the client
            tok = ByteTokenizer()
            engine = LoraEngine(tok, "ok", max_context=4096)
            engine.model_path = str(Path(d) / "m.basalt")
            engine.spawn = ("basalt", ["--model", "m.basalt", "--lora-vram-mib", "64"], None, None, None)
            svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
            svc.lora = Adapters([], folder=folder)
            httpd = serve(Router([svc]), port=0)
            try:
                for name in ("null", "deep"):
                    with self.subTest(load=name):
                        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/load_lora_adapter",
                                                     method="POST", headers={"Content-Type": "application/json"},
                                                     data=json.dumps({"lora_name": name, "lora_path": name}).encode())
                        with urllib.request.urlopen(req, timeout=30) as r:
                            self.assertEqual(r.status, 200)
                        self.assertEqual(engine.commands[-1].split(maxsplit=4)[4], os.path.realpath(bad[name]))
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_the_scratch_rows_are_the_engines(self):
        from serve.api.lora_size import SCRATCH_ROWS
        import re
        text = (ROOT / "include" / "basalt" / "lora" / "adapter.hpp").read_text(encoding="utf-8")
        m = re.search(r"constexpr\s+int\s+kScratchRows\s*=\s*(\d+)\s*;", text)
        self.assertIsNotNone(m, "basalt::lora::kScratchRows is gone from include/basalt/lora/adapter.hpp")
        self.assertEqual(int(m.group(1)), SCRATCH_ROWS)

    def start(self, entry: dict, known=frozenset({"--lora-vram-mib", "--max-context"})):
        """server.main() over a config of one model with `entry`'s settings, to the end of its checks: (exit code, stderr,
        the registry's slot). The engine is a stand-in that never starts; the model's engine words are its args."""
        import io
        import time as time_mod
        from unittest import mock
        from serve import server
        err, made = io.StringIO(), []

        class Spy(server.Registry):
            def __init__(self, *a):
                super().__init__(*a)
                made.append(self)
        real_sleep, real_thread, checks = time_mod.sleep, threading.Thread, []

        def thread(*a, **k):
            th = real_thread(*a, **k)
            if k.get("name") == "register":
                checks.append(th)
            return th

        def sleep(seconds):
            if threading.current_thread() is not threading.main_thread():
                return real_sleep(seconds)
            if made and made[0].done:
                if checks:
                    checks[0].join(30)
                    if made[0].fatal is not None:
                        return
                raise KeyboardInterrupt
            real_sleep(0.01)

        def config(spec, binary):
            return {"args": ["--model", spec.path, *spec.engine_words], "engine_bin": binary, "log": None,
                    "tokenizer": {"vocab.json": b"{}", "merges.txt": b"", "token_type.json": b"[]"},
                    "model_name": spec.alias or Path(spec.path).name}
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d) / "eng"
            eng.write_bytes(b"")
            (Path(d) / "m.basalt").write_bytes(b"")
            conf = Path(d) / "c.json"
            conf.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt", **entry}]}))
            args = ["server", "--config", str(conf), "--engine-bin", str(eng), "--lazy", "--port", "0"]
            with mock.patch.object(sys, "argv", args), mock.patch.object(sys, "stderr", err), \
                    mock.patch("serve.engine.modelfile.model_config", side_effect=config), \
                    mock.patch.object(server, "model_plan", side_effect=lambda *a: {"devices": "0", "cards": [{"smi": 0}]}), \
                    mock.patch.object(server, "flag_refused", side_effect=lambda *a: False), \
                    mock.patch.object(server, "engine_flags_of", return_value=set(known)), \
                    mock.patch.object(server, "Registry", Spy), mock.patch.object(server.threading, "Thread", thread), \
                    mock.patch.object(server.time, "sleep", sleep), \
                    mock.patch.object(server, "serve", side_effect=lambda *a, **k: mock.MagicMock()):
                try:
                    code = server.main()
                except SystemExit as e:
                    code = e.code
        return code, err.getvalue(), made[0].slots[0] if made else None

    def spawned(self, slot) -> list[str]:
        return slot.svc.engine.spawn[1]

    def test_the_start_keeps_the_room_its_adapters_need(self):
        from serve.api.lora_size import mib, need_bytes, size_of
        with tempfile.TemporaryDirectory() as d:
            path = write_adapter(Path(d), "gguf")
            need = mib(need_bytes([size_of(path)]))
            code, err, slot = self.start({"lora": {"domain": str(path)}})
            self.assertEqual(slot.state, "ready", (code, err, slot.error))
            words = self.spawned(slot)
            self.assertEqual(words[words.index("--lora-vram-mib") + 1], str(need))
            self.assertEqual(words.count("--lora-vram-mib"), 1)
            # the user's number, when it holds them: theirs alone
            code, err, slot = self.start({"lora": {"domain": str(path)}, "lora-vram-mib": need + 50})
            self.assertEqual(slot.state, "ready", (code, err, slot.error))
            words = self.spawned(slot)
            self.assertEqual((words.count("--lora-vram-mib"), words[words.index("--lora-vram-mib") + 1]), (1, str(need + 50)))
            # too small: the start of that model stops, and says the number
            code, err, slot = self.start({"lora": {"domain": str(path)}, "lora-vram-mib": need - 1})
            self.assertEqual(slot.state, "failed")
            self.assertEqual(slot.error, f"lora: the adapters of the start need {need} MiB of VRAM, --lora-vram-mib "
                                         f"{need - 1} keeps less: give --lora-vram-mib {need} or more")
            # no adapter: no flag; an engine without the flag: none either (it says it cannot apply adapters when placed); a
            # file the server cannot read: nothing kept for it (the engine says what it is when it places it)
            junk = Path(d) / "junk.gguf"
            junk.write_bytes(b"GGUF")
            for entry, known in (({}, {"--lora-vram-mib"}), ({"lora": {"domain": str(path)}}, {"--max-context"}),
                                 ({"lora": {"junk": str(junk)}}, {"--lora-vram-mib"})):
                with self.subTest(entry=entry, known=known):
                    code, err, slot = self.start(entry, known)
                    self.assertEqual(slot.state, "ready", (code, err, slot.error))
                    self.assertNotIn("--lora-vram-mib", self.spawned(slot))

    def test_a_hot_load_that_does_not_fit_is_refused_with_the_number(self):
        from serve.api.lora_size import mib, need_bytes, size_of
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "lora"
            folder.mkdir()
            path = write_adapter(folder, "gguf")
            two = mib(need_bytes([size_of(path), size_of(path)]))
            tok = ByteTokenizer()
            engine = LoraEngine(tok, "ok", max_context=4096)
            engine.model_path = str(Path(d) / "m.basalt")
            svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name="m")
            svc.lora = Adapters([("domain", str(path), 1.0)], folder=folder)
            httpd = serve(Router([svc]), port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"

            def load(name):
                req = urllib.request.Request(base + "/v1/load_lora_adapter", method="POST",
                                             data=json.dumps({"lora_name": name, "lora_path": "a.gguf"}).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=30) as r:
                        return r.status, json.loads(r.read().decode())
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.loads(e.read().decode())
            try:
                self.assertGreater(two, 1)
                for kept in (two - 1, 0):                   # one MiB short of what both need, or none kept: refused
                    with self.subTest(kept=kept):
                        engine.spawn = ("basalt", ["--model", "m.basalt", "--lora-vram-mib", str(kept)], None, None, None)
                        sent = len(engine.commands)
                        code, body = load("second")
                        self.assertEqual(code, 409, body)
                        self.assertEqual(body["error"]["message"],
                                         f"lora: second does not fit in the {kept} MiB of VRAM kept for adapters (with it "
                                         f"they need {two}): start the model with --lora-vram-mib {two}")
                        self.assertEqual(len(engine.commands), sent)            # refused before LORA LOAD
                # said at once, before the wait for a gap: a model not loaded hears that the room is short, not "load it"
                engine.alive = lambda: False
                code, body = load("second")
                self.assertEqual(code, 409, body)
                self.assertIn("does not fit in the 0 MiB of VRAM kept for adapters", body["error"]["message"])
                engine.alive = lambda: True
                engine.spawn = ("basalt", ["--model", "m.basalt", "--lora-vram-mib", str(two)], None, None, None)
                code, body = load("second")
                self.assertEqual(code, 200, body)
                self.assertTrue(engine.commands[-1].startswith("LORA LOAD 1 0 "))
            finally:
                httpd.shutdown()
                httpd.server_close()


class Package(unittest.TestCase):
    def test_the_release_carries_the_names(self):
        spec = importlib.util.spec_from_file_location("package_release", ROOT / "tools" / "package_release.py")
        rel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rel)
        self.assertIn("data/lora", rel.TREES)
        self.assertTrue((ROOT / "data" / "lora" / "names.json").is_file())


if __name__ == "__main__":
    unittest.main()
