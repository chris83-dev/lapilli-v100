"""(Lapilli, v0.13, the model configurator) The drafts on or off from the page: the kept file, the start's order (the command
line or --config first, then the page, then the engine's own window), the change applied by restarting the engine (and
undone when it cannot start), the refusals, and the route."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import settings as page
from serve.engine.errors import EngineStartError
from serve.tests import test_engine_settings as base


class KeptAndRewritten(unittest.TestCase):
    def test_kept_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            page.save(p, {"drafts": "off", "vision": "on"})
            self.assertEqual(page.load(p), {"drafts": "off", "vision": "on"})
            p.write_text(json.dumps({"drafts": "maybe"}), encoding="utf-8")
            self.assertEqual(page.load(p), {})                          # a value it does not know is dropped

    def test_argument_rewrites(self):
        a = ["--model", "m", "--spec", "8", "--kv", "int8"]
        self.assertEqual(page.with_drafts(a, False), ["--model", "m", "--kv", "int8", "--spec", "0"])
        self.assertEqual(page.with_drafts(a, True), ["--model", "m", "--kv", "int8"])
        self.assertEqual(page.with_drafts(["--spec=4", "--model", "m"], True), ["--model", "m"])
        self.assertEqual(page.with_drafts(["--model", "m", "--spec", "0"], True), ["--model", "m"])
        self.assertEqual(page.spec_of(["--spec", "8", "--spec=0"]), 0)
        self.assertIsNone(page.spec_of(["--model", "m"]))
        self.assertIsNone(page.spec_of(["--spec", "x"]))


class StartOrder(unittest.TestCase):
    """page_settings_for on a model file it can read: what the engine is started with, and where the drafts come from."""

    def settings_for(self, saved, file_engine=(), cli_engine=()):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            store = Path(d)
            if saved is not None:
                page.save(store / page.FILE, saved)
            mf = types.SimpleNamespace(read=lambda name: json.dumps({"gguf_kv": {"x.context_length": 65536}}),
                                       sections={})
            a = types.SimpleNamespace(model="m.basalt", kv_pool=True, max_running=0, vision=None)
            fe, ce = list(file_engine), list(cli_engine)
            with mock.patch("serve.engine.modelfile.ModelFile", return_value=mf), \
                    mock.patch("serve.engine.modelfile.cache_dir", return_value=store):
                _, ps = server.page_settings_for(a, fe, ce)
            return ps, fe + ce

    def test_default_leaves_the_engine_its_window(self):
        ps, words = self.settings_for(None)
        self.assertEqual((ps["drafts_source"], ps["drafts_kept"]), ("default", None))
        self.assertIsNone(page.spec_of(words))

    def test_the_page_turns_them_off(self):
        ps, words = self.settings_for({"drafts": "off"})
        self.assertEqual((ps["drafts_source"], ps["drafts_kept"]), ("page", "off"))
        self.assertEqual(page.spec_of(words), 0)

    def test_the_page_on_adds_nothing(self):
        ps, words = self.settings_for({"drafts": "on"})
        self.assertEqual(ps["drafts_source"], "page")
        self.assertIsNone(page.spec_of(words))

    def test_the_command_line_and_the_config_win(self):
        for fe, ce in ((["--spec", "4"], []), ([], ["--spec", "0"])):
            ps, words = self.settings_for({"drafts": "off"}, fe, ce)
            self.assertEqual(ps["drafts_source"], "command line")
            self.assertEqual(words.count("--spec"), 1)                  # nothing added to theirs


class FailsWithoutDrafts(base.SpawnEngine):
    """An engine whose start without the drafter fails (to prove the way back)."""

    def restart(self, tries=None):
        if page.spec_of(self.spawn[1]) == 0:
            self.starts.append(list(self.spawn[1]))
            self.loaded_now = False
            raise EngineStartError("the drafter's memory plan failed")
        super().restart(tries)


class Applied(base.Applied):
    def setUp(self):
        super().setUp()
        self.svc.page_settings.update({"drafts_source": "default", "drafts_kept": None, "drafts_window": 8})
        self.engine.info = {"spec": "8"}

    def test_get_says_the_window_and_the_source(self):
        code, body = self.request("/api/engine-settings")
        self.assertEqual(code, 200)
        self.assertEqual(body["drafts"], {"value": "on", "window": 8, "available": True, "source": "default"})

    def test_off_then_on(self):
        code, body = self.request("/api/engine-settings", {"drafts": "off"})
        self.assertEqual((code, body["status"], body["drafts"]), (202, "pending", "off"))
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(page.spec_of(self.engine.starts[-1]), 0)
        self.assertIn("--vision", self.engine.starts[-1])              # the rest unchanged
        self.assertEqual(page.context_of(self.engine.starts[-1]), 32768)
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"drafts": "off"})
        self.engine.info = {"spec": "0"}                                # what the engine says once restarted
        d = self.svc.engine_settings()["drafts"]
        self.assertEqual((d["value"], d["window"], d["available"], d["source"]), ("off", 0, True, "page"))
        run = {r["flag"]: r for r in self.svc.engine_running()}
        self.assertEqual((run["--spec"]["value"], run["--spec"]["source"]), ("0", "page"))
        self.request("/api/engine-settings", {"drafts": "on"})
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertIsNone(page.spec_of(self.engine.starts[-1]))
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"drafts": "on"})

    def test_refusals(self):
        for body, why in (({"drafts": "maybe"}, "drafts: on or off"),
                          ({"drafts": True}, "drafts: on or off")):
            code, out = self.request("/api/engine-settings", body)
            self.assertEqual(code, 400)
            self.assertIn(why, json.dumps(out))
        self.svc.page_settings["drafts_source"] = "command line"
        code, out = self.request("/api/engine-settings", {"drafts": "off"})
        self.assertEqual(code, 400)
        self.assertIn("--spec", json.dumps(out))
        self.svc.page_settings.update({"drafts_source": "default", "drafts_window": 0})
        self.engine.info = {"spec": "0"}
        code, out = self.request("/api/engine-settings", {"drafts": "off"})
        self.assertEqual(code, 400)
        self.assertIn("no drafter", json.dumps(out))
        self.assertEqual(page.load(self.svc.page_settings["path"]), {})    # nothing kept
        self.assertEqual(self.engine.starts, [])                           # nothing restarted

    # the parent's own tests run in their own class
    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None


class GoesBack(base.Applied):
    def setUp(self):
        super().setUp()
        self.engine.__class__ = FailsWithoutDrafts
        self.svc.page_settings.update({"drafts_source": "default", "drafts_kept": None, "drafts_window": 8})

    def test_off_that_cannot_start_goes_back(self):
        self.request("/api/engine-settings", {"drafts": "off"})
        st = self.wait_state("failed", "ok")
        self.assertEqual((st["status"], st["restored"]), ("failed", True))
        self.assertIn("drafter's memory plan", st["error"])
        self.assertIsNone(page.spec_of(self.engine.starts[-1]))          # back on the drafts
        self.assertTrue(self.engine.alive())
        self.assertEqual(page.load(self.svc.page_settings["path"]), {})  # nothing kept
        self.assertEqual(self.svc.engine_settings()["drafts"]["value"], "on")

    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None
    test_refusals = None


if __name__ == "__main__":
    unittest.main()
